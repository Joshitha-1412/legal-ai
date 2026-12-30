"""ML models for legal document analysis, risk classification, and similarity."""

from __future__ import annotations

import logging
import math
import os
import re
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

logger = logging.getLogger(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
RISK_MODEL_PATH = os.path.join(MODELS_DIR, "risk_classifier.joblib")
CLAUSE_MODEL_PATH = os.path.join(MODELS_DIR, "clause_classifier.joblib")

RISK_LABELS = ["Low", "Medium", "High", "Critical"]

# Curated training corpus for legal risk classification.
# Each tuple: (legal text snippet, risk_label_index)
# 0 = Low, 1 = Medium, 2 = High, 3 = Critical
RISK_TRAINING_DATA: List[Tuple[str, int]] = [
    # Low risk (0)
    (
        "This mutual non-disclosure agreement includes clear confidentiality terms, "
        "a capped liability limited to fees paid over twelve months, 30 days written notice "
        "for termination for convenience, standard governing law, and force majeure protection.",
        0,
    ),
    (
        "Each party's aggregate liability under this Agreement shall not exceed the total fees "
        "paid in the preceding twelve months. Neither party is liable for indirect or consequential damages. "
        "Either party may terminate upon thirty days written notice.",
        0,
    ),
    (
        "Confidential information shall be protected using reasonable care for three years. "
        "Disputes shall be resolved amicably by good faith negotiation and mediation before arbitration. "
        "Invoices are payable net 30 days after receipt.",
        0,
    ),
    (
        "The Supplier warrants that services will be performed in a professional manner consistent "
        "with industry standards. Force majeure excuses delay beyond reasonable control. "
        "Modifications must be signed in writing by both parties.",
        0,
    ),
    (
        "Standard employment offer letter specifying base salary, paid time off, benefits, "
        "confidentiality of proprietary materials, clear notice period, and at-will terms "
        "governed by state labor law.",
        0,
    ),
    (
        "Software license agreement granting non-exclusive use, reasonable data protection "
        "obligations, SLA uptime target with service credits, refund on termination for cause, "
        "and balanced mutual indemnification for third-party IP claims.",
        0,
    ),
    (
        "Lease agreement stating monthly rent, refundable security deposit, maintenance "
        "responsibilities, renewal notice window, habitability warranty, and insurance coverage "
        "for both landlord and tenant.",
        0,
    ),
    (
        "Consulting statement of work with defined milestones, acceptance criteria, payment "
        "schedule of 50 percent upfront and 50 percent on delivery, IP ownership assigned upon "
        "full payment, and mutual limitation of liability.",
        0,
    ),
    (
        "Vendor agreement with standard confidentiality, data encryption requirements, "
        "annual audit right with reasonable notice, termination for convenience with 60 days "
        "notice, and liability capped at contract value.",
        0,
    ),
    (
        "Mutual collaboration memorandum outlining non-binding objectives, term of one year, "
        "shared publicity approval, independent contractor status, governing law, and severability.",
        0,
    ),
    (
        "Maintenance services contract covering scheduled preventive inspections, replacement "
        "parts warranty for twelve months, net 45 payment terms, and clear dispute escalation.",
        0,
    ),
    (
        "Privacy notice describing lawful data collection, user consent, right to deletion, "
        "retention limits, encryption in transit and at rest, and contact details for privacy inquiries.",
        0,
    ),
    # Medium risk (1)
    (
        "Agreement renews automatically for successive one-year terms unless written notice of "
        "non-renewal is delivered 90 days prior. Late payments accrue interest at 1.5 percent per month. "
        "Governing law is set in a foreign jurisdiction.",
        1,
    ),
    (
        "Contractor grants Client an irrevocable license to background tools. Termination for "
        "convenience requires a 60 day notice and payment for work in progress plus demobilization fee. "
        "Warranty disclaimer limits remedies to re-performance only.",
        1,
    ),
    (
        "Subcontracting is permitted with prior notice. Exclusivity applies within the designated "
        "sales territory for two years. Disputes are resolved by binding arbitration with each party "
        "bearing its own legal fees.",
        1,
    ),
    (
        "Non-solicitation clause restricts hiring employees or contacting customers for 18 months "
        "after termination. Price increases up to 8 percent annually are allowed upon notice. "
        "Confidentiality survives for five years.",
        1,
    ),
    (
        "Licensee shall maintain records subject to vendor audit on ten days notice. "
        "Underpayment exceeding five percent requires reimbursement of reasonable audit costs. "
        "Liability cap excludes confidentiality obligations.",
        1,
    ),
    (
        "Payment terms are net 90 days with partial set-off rights reserved by Buyer. "
        "Service level credits are the sole and exclusive remedy for downtime events. "
        "Force majeure does not excuse payment obligations.",
        1,
    ),
    (
        "Services are provided on an as-is basis except as expressly stated. Customer must "
        "notify Vendor of defects within fifteen days or waive warranty claims. "
        "Assignment requires consent not unreasonably withheld.",
        1,
    ),
    (
        "One-way non-disclosure agreement favoring the disclosing party with broad definition "
        "of confidential information and injunctive relief available without bond. "
        "No explicit return-or-destruction exception for automated backups.",
        1,
    ),
    (
        "Minimum purchase commitment applies each quarter. Failure to meet volume triggers "
        "repricing to standard list rates. Governing law is Delaware with mandatory venue in state court.",
        1,
    ),
    (
        "Amendment allows unilateral updates to online terms with thirty days email notice. "
        "Continued use constitutes acceptance. Liability is limited to three months of fees.",
        1,
    ),
    (
        "Intellectual property improvements developed during the engagement are jointly owned "
        "without clear accounting rules. Term runs three years with no convenience termination.",
        1,
    ),
    (
        "Escrow arrangement omitted and source code access limited. Support hours exclude "
        "weekends and holidays. Customer assumes responsibility for regulatory filing compliance.",
        1,
    ),
    # High risk (2)
    (
        "Party A shall indemnify, defend, and hold harmless Party B from and against any and all "
        "claims, damages, losses, and expenses arising out of or relating to this Agreement without "
        "reciprocal indemnification. Unilateral termination for convenience with immediate effect.",
        2,
    ),
    (
        "Contractor agrees to a non-compete covenant preventing engagement in any similar business "
        "worldwide for five years. Breach triggers liquidated damages of $250,000 plus attorney fees.",
        2,
    ),
    (
        "Vendor disclaims all warranties, express or implied, and accepts no liability whatsoever "
        "for data loss, security breaches, or service interruptions. Customer waives right to jury trial "
        "and class action participation.",
        2,
    ),
    (
        "Failure to meet any milestone incurs a penalty of 2 percent of total contract value per week "
        "and accelerates all remaining payments immediately. No force majeure clause is provided.",
        2,
    ),
    (
        "All pre-existing intellectual property and future inventions conceived during or within "
        "two years after the term are irrevocably assigned to Company without additional compensation.",
        2,
    ),
    (
        "Late balances accrue penalty interest at 24 percent per annum compounded monthly. "
        "Company may suspend all access immediately without notice and retain customer data "
        "until disputed invoices are paid in full.",
        2,
    ),
    (
        "Agreement contains no confidentiality protections, no data breach notification obligation, "
        "and no liability limitation cap. Customer grants perpetual unrestricted right to sell and "
        "sublicense submitted content.",
        2,
    ),
    (
        "Mandatory exclusive binding arbitration in a foreign country under foreign law with "
        "loser pays all arbitration costs and legal fees. Any court claim must be filed within "
        "six months or is permanently barred.",
        2,
    ),
    (
        "Tenant waives all rights to offset rent, notice of default, and statutory habitability "
        "protections. Landlord may enter premises at any time without notice and increase rent "
        "unilaterally with ten days warning.",
        2,
    ),
    (
        "Company reserves sole discretion to terminate agreement without cause and forfeit all "
        "accrued commissions, bonuses, and unpaid deliverables. Indemnification survives perpetually.",
        2,
    ),
    (
        "Sole and broad personal guarantee required from founder covering all corporate debts, "
        "penalties, legal expenses, and future extensions without monetary cap or release condition.",
        2,
    ),
    (
        "Automatic renewal for five years with no reminder notice and an early termination fee "
        "equal to 100 percent of remaining contract balance. Unilateral price adjustments allowed.",
        2,
    ),
    # Critical risk (3)
    (
        "Supplier assumes unlimited liability for all direct, indirect, punitive, and consequential "
        "damages including third-party regulatory fines, with irrevocable personal guarantee, "
        "broad indemnification for all losses including the other party's own gross negligence.",
        3,
    ),
    (
        "Party agrees to indemnify and hold harmless counterparty for all losses, criminal penalties, "
        "tax liabilities, and environmental damages without cap, even where caused solely by the "
        "indemnified party's willful misconduct or fraud.",
        3,
    ),
    (
        "Unconditional confession of judgment, waiver of all legal defenses, waiver of due process "
        "and appeal rights, immediate seizure of collateral assets without court order, and "
        "penalty interest exceeding 36 percent per annum.",
        3,
    ),
    (
        "Company has zero liability under any theory of law including fraud, gross negligence, "
        "or willful breach while Client carries unlimited liability, perpetual worldwide non-compete, "
        "and immediate forfeiture of all assets upon any alleged breach.",
        3,
    ),
    (
        "Agreement mandates illegal kickback payments, falsification of compliance records, "
        "waiver of mandatory statutory worker safety laws, and prohibits reporting violations "
        "to government regulators or law enforcement.",
        3,
    ),
    (
        "Irrevocable power of attorney authorizing unilateral sale of real property, bank account "
        "withdrawal, and assumption of unlimited debt obligations with no fiduciary duty, no audit "
        "right, and no termination option.",
        3,
    ),
    (
        "Blanket release of all present and future unknown claims including bodily injury, "
        "wrongful death, and statutory violations; party accepts unlimited liquidated penalties "
        "and uncapped third-party indemnification with no insurance or termination rights.",
        3,
    ),
    (
        "Immediate forfeiture of entire equity stake and intellectual property without compensation, "
        "coupled with uncapped personal liability, mandatory unilateral indemnification for all "
        "losses, and prohibition on seeking legal counsel or judicial review.",
        3,
    ),
    (
        "Cross-default triggers immediate acceleration of all loans plus 40 percent default interest, "
        "punitive damages, seizure of intellectual property, and unlimited indemnification including "
        "the lender's negligence and regulatory sanctions.",
        3,
    ),
    (
        "Contract lacks termination rights, payment terms, governing law, confidentiality, and "
        "dispute resolution while imposing unlimited liability, perpetual assignment of all rights, "
        "and automatic severe monetary penalties without cure period.",
        3,
    ),
]

# Curated training corpus for clause classification
CLAUSE_TRAINING_DATA: List[Tuple[str, str]] = [
    ("Confidential information trade secrets proprietary data non-disclosure obligation", "Confidentiality"),
    ("Receiving party shall not disclose proprietary materials to third parties without consent", "Confidentiality"),
    ("Either party may terminate this agreement upon thirty days written notice for cause or convenience", "Termination"),
    ("Upon expiration or cancellation all rights cease and materials must be returned immediately", "Termination"),
    ("Aggregate liability shall not exceed fees paid damages exclusion indirect consequential loss", "Liability"),
    ("In no event shall either party be liable for lost profits punitive or special damages", "Liability"),
    ("Customer shall pay invoice amounts within thirty days compensation fee billing schedule", "Payment Terms"),
    ("Late payments accrue interest charges expenses reimbursement monthly retainer", "Payment Terms"),
    ("This agreement shall be governed by and construed under the laws of jurisdiction venue courts", "Governing Law"),
    ("Choice of law applies exclusively to state statutes without conflict of law principles", "Governing Law"),
    ("Party shall indemnify defend and hold harmless counterparty from third party claims losses", "Indemnification"),
    ("Indemnifying party covers legal fees settlements judgments and regulatory penalties", "Indemnification"),
    ("Neither party is liable for delays caused by acts of god natural disaster war force majeure", "Force Majeure"),
    ("Performance excused during events beyond reasonable control including pandemic or strike", "Force Majeure"),
    ("Provider warrants services conform to specifications merchantability fitness guarantee", "Warranty"),
    ("Disclaimer of implied warranties representation of authority and compliance", "Warranty"),
    ("All intellectual property patents copyrights trademarks software ownership assigned", "Intellectual Property"),
    ("License grant background IP derivative works moral rights and work made for hire", "Intellectual Property"),
    ("Disputes resolved by binding arbitration mediation escalation negotiation AAA rules", "Dispute Resolution"),
    ("Waiver of jury trial class action court injunction equitable relief settlement", "Dispute Resolution"),
]

# Risk pattern rules with category mapping and severity weight (used alongside ML predictions)
RISK_CATEGORY_PATTERNS: Dict[str, Dict[str, Any]] = {
    "Liability": {
        "important": True,
        "base_missing": 58,
        "high_patterns": [
            (r"\bunlimited liability\b", "Unlimited liability exposure", 38),
            (r"\bno liability\b|\bnot liable\b|\bzero liability\b", "Blanket liability exclusion", 26),
            (r"\bconsequential damages\b|\bpunitive damages\b", "Consequential/punitive damages clause", 18),
            (r"\bpersonal guarantee\b", "Personal guarantee exposure", 32),
            (r"\bwaiv(?:e|es|er) (?:all )?(?:legal )?defenses\b", "Waiver of legal defenses", 30),
        ],
        "present_patterns": [r"\bliability\b", r"\bdamages\b", r"\blimit(?:ed|ation) of liability\b"],
        "mitigation_patterns": [r"\bnot exceed\b|\bliability cap\b|\bcapped\b|\bpreceding twelve\b"],
    },
    "Indemnification": {
        "important": True,
        "base_missing": 45,
        "high_patterns": [
            (r"\bindemnif\w+.*(?:all losses|own negligence|willful misconduct|gross negligence)\b", "Uncapped/overbroad indemnification", 38),
            (r"\bhold harmless\b.*(?:any and all|unlimited|without cap)", "Broad hold-harmless obligation", 30),
            (r"\bsole(?:ly)?\s+indemnif", "One-sided indemnification obligation", 24),
            (r"\bregulatory fines\b|\bcriminal penalties\b", "Indemnity covers fines/penalties", 28),
        ],
        "present_patterns": [r"\bindemnif\w+\b", r"\bhold harmless\b"],
        "mitigation_patterns": [r"\bmutual indemnif\w+\b|\breciprocal\b"],
    },
    "Termination": {
        "important": True,
        "base_missing": 55,
        "high_patterns": [
            (r"\bno termination\b|\birrevocable\b|\bwithout termination\b", "Restricted or missing exit rights", 32),
            (r"\bearly termination fee\b|\bforfeit(?:ure)?\b", "Severe early termination/forfeiture fee", 26),
            (r"\bautomatic(?:ally)? renew(?:s|al)?\b", "Auto-renewal lock-in clause", 18),
            (r"\bimmediate effect\b|\bwithout cause\b|\bwithout notice\b", "Immediate unilateral termination", 20),
        ],
        "present_patterns": [r"\bterminat\w+\b", r"\bcancell?\w+\b", r"\bnotice\b"],
        "mitigation_patterns": [r"\b(?:30|thirty|60|sixty)\s*days?['’]?\s*written notice\b|\bcure period\b"],
    },
    "Confidentiality": {
        "important": True,
        "base_missing": 52,
        "high_patterns": [
            (r"\bno confidentiality\b", "Explicit absence of confidentiality", 36),
            (r"\bperpetual(?:ly)?\b.*(?:non-compete|restrict|confidential)", "Perpetual confidentiality/restriction", 18),
            (r"\bdata breach\b|\bsecurity breach\b", "Data/security breach exposure", 22),
            (r"\bwithout consent\b|\bsell and sublicense\b", "Unrestricted data/content sharing", 28),
        ],
        "present_patterns": [r"\bconfidential\w*\b", r"\bnon-disclosure\b", r"\bnda\b", r"\bproprietary\b", r"\btrade secret\b"],
        "mitigation_patterns": [r"\breasonable care\b|\bencryption\b|\bdata protection\b"],
    },
    "Payment": {
        "important": True,
        "base_missing": 48,
        "high_patterns": [
            (r"\binterest\b.{0,25}\b(?:[1-9][0-9]|2[0-9]|3[0-9]|4[0-9])%\b", "High penalty interest rate detected", 28),
            (r"\bliquidated damages\b|\bpenalty\b|\bpenalties\b", "Liquidated damages / penalty clause", 26),
            (r"\baccelerat(?:e|ion)\b.*(?:payment|loan|debt)", "Payment acceleration trigger", 28),
            (r"\bnet\s*(?:90|120)\b", "Extended payment cycle (Net 90+)", 16),
            (r"\bunilateral price\b|\bprice increase\b", "Unilateral price adjustment right", 20),
        ],
        "present_patterns": [r"\bpayment\b", r"\binvoice\b", r"\bfee\w*\b", r"\bcompensation\b", r"\bsalary\b", r"\brent\b", r"\$\s*\d+"],
        "mitigation_patterns": [r"\bnet\s*(?:15|30|45)\b|\brefund\b"],
    },
    "IP / Non-Compete": {
        "important": False,
        "base_missing": 20,
        "high_patterns": [
            (r"\bnon-compete\b|\bnoncompete\b", "Non-compete restriction present", 30),
            (r"\bnon-solicitation\b", "Non-solicitation restriction", 18),
            (r"\bworldwide\b.{0,30}\b(?:year|perpetual|irrevocable)\b", "Worldwide long-duration restriction", 24),
            (r"\birrevocably assign\w*\b|\ball (?:pre-existing )?intellectual property\b", "Broad IP assignment clause", 26),
            (r"\bexclusiv(?:e|ity)\b", "Exclusivity obligation", 16),
        ],
        "present_patterns": [r"\bintellectual property\b", r"\bcopyright\b", r"\bpatent\b", r"\btrademark\b", r"\blicense\b"],
        "mitigation_patterns": [r"\bbackground ip\b|\bnon-exclusive\b|\bupon full payment\b"],
    },
    "Governing Law": {
        "important": False,
        "base_missing": 38,
        "high_patterns": [
            (r"\bforeign jurisdiction\b|\bforeign law\b|\bforeign country\b", "Foreign jurisdiction / governing law", 26),
            (r"\bwaiv\w*\s+(?:right to )?jury trial\b|\bclass action\b", "Jury trial / class action waiver", 22),
            (r"\bconfession of judgment\b", "Confession of judgment clause", 42),
            (r"\bbinding arbitration\b", "Mandatory binding arbitration", 14),
        ],
        "present_patterns": [r"\bgoverning law\b", r"\bjurisdiction\b", r"\bvenue\b", r"\barbitration\b", r"\bchoice of law\b"],
        "mitigation_patterns": [r"\bmediation\b|\bgood faith negotiation\b"],
    },
    "Warranty": {
        "important": False,
        "base_missing": 32,
        "high_patterns": [
            (r"\bas-is\b|\bdisclaims? all warranties\b", "Blanket warranty disclaimer", 24),
            (r"\bsole and exclusive remedy\b", "Restricted sole remedy clause", 16),
            (r"\bwithout warranty\b", "Missing warranty protection", 22),
        ],
        "present_patterns": [r"\bwarrant\w*\b", r"\bguarantee\b", r"\brepresentation\b"],
        "mitigation_patterns": [r"\bindustry standards\b|\bprofessional manner\b"],
    },
    "Force Majeure": {
        "important": False,
        "base_missing": 36,
        "high_patterns": [
            (r"\bno force majeure\b", "Explicit exclusion of force majeure", 30),
            (r"\bdoes not excuse\b", "Limited force majeure excuse", 14),
        ],
        "present_patterns": [r"\bforce majeure\b", r"\bact of god\b", r"\bbeyond reasonable control\b"],
        "mitigation_patterns": [r"\bforce majeure excuses\b"],
    },
    "Compliance": {
        "important": False,
        "base_missing": 22,
        "high_patterns": [
            (r"\bfraud\b|\bkickback\b|\bfalsification\b|\billegal\b", "Severe legal/compliance red flag", 44),
            (r"\bprohibits reporting\b|\bwaiver of (?:mandatory )?statutory\b", "Regulatory/statutory rights restriction", 38),
            (r"\btax liabilit\w+\b|\benvironmental damages\b", "Tax or environmental exposure", 24),
            (r"\baudit\b", "Audit rights / compliance burden", 10),
        ],
        "present_patterns": [r"\bcompliance\b", r"\bregulat\w+\b", r"\bstatutory\b", r"\blawful\b", r"\bgdpr\b", r"\bprivacy\b"],
        "mitigation_patterns": [r"\bdata encryption\b|\bright to deletion\b|\bconsent\b"],
    },
}

LEGAL_LEXICON = {
    "agreement", "contract", "party", "parties", "liability", "indemnification", "indemnify",
    "hold harmless", "confidentiality", "confidential", "non-disclosure", "proprietary",
    "trade secret", "termination", "terminate", "cancellation", "notice period", "cure period",
    "breach", "default", "damages", "consequential damages", "liquidated damages", "penalty",
    "payment terms", "invoice", "compensation", "interest rate", "fee", "warranty", "guarantee",
    "representation", "governing law", "jurisdiction", "venue", "arbitration", "mediation",
    "force majeure", "intellectual property", "copyright", "patent", "trademark", "license",
    "assignment", "non-compete", "non-solicitation", "exclusivity", "obligation", "obligations",
    "covenant", "waiver", "severability", "amendment", "compliance", "audit", "privacy",
    "data protection", "dispute resolution", "force majeure", "renewal", "escrow", "collateral",
    "fiduciary", "negligence", "gross negligence", "willful misconduct", "force majeure",
    "subcontracting", "indemnity", "remedy", "injunctive relief", "jurisdiction", "statute",
}

CLAUSE_DEFAULT_SEVERITY = {
    "Indemnification": "high",
    "Liability": "high",
    "Termination": "high",
    "Confidentiality": "high",
    "Payment Terms": "high",
    "Intellectual Property": "medium",
    "Governing Law": "medium",
    "Warranty": "medium",
    "Dispute Resolution": "medium",
    "Force Majeure": "low",
}

STOPWORDS = {
    "the", "and", "for", "that", "this", "with", "from", "your", "have", "will", "shall",
    "are", "not", "but", "was", "were", "has", "had", "been", "into", "such", "may", "can",
    "any", "all", "its", "their", "our", "they", "them", "who", "which", "where", "when",
    "what", "than", "then", "also", "only", "other", "more", "most", "under", "over", "upon",
    "between", "without", "within", "during", "before", "after", "above", "below", "each",
    "both", "either", "neither", "must", "should", "would", "could", "there", "here", "does",
    "did", "doing", "very", "just", "being", "about", "through", "including", "page", "section",
}


class LegalMLEngine:
    """Self-contained scikit-learn ML suite for legal document analysis."""

    def __init__(self, models_dir: str = MODELS_DIR) -> None:
        self.models_dir = models_dir
        os.makedirs(self.models_dir, exist_ok=True)
        self.risk_model_path = os.path.join(self.models_dir, "risk_classifier.joblib")
        self.clause_model_path = os.path.join(self.models_dir, "clause_classifier.joblib")

        self.risk_lr_pipeline: Optional[Pipeline] = None
        self.risk_rf_pipeline: Optional[Pipeline] = None
        self.clause_pipeline: Optional[Pipeline] = None
        self.trained = False
        self.model_info: Dict[str, Any] = {}

        self._load_or_train_models()

    # ------------------------------------------------------------------
    # Training & Persistence
    # ------------------------------------------------------------------
    def _load_or_train_models(self) -> None:
        loaded = False
        if os.path.exists(self.risk_model_path) and os.path.exists(self.clause_model_path):
            try:
                risk_bundle = joblib.load(self.risk_model_path)
                clause_bundle = joblib.load(self.clause_model_path)
                self.risk_lr_pipeline = risk_bundle["lr"]
                self.risk_rf_pipeline = risk_bundle["rf"]
                self.clause_pipeline = clause_bundle["nb"]
                self.model_info = risk_bundle.get("meta", {})
                loaded = True
                self.trained = True
                logger.info("Loaded persisted ML models from %s", self.models_dir)
            except Exception as exc:
                logger.warning("Failed loading cached ML models (%s); retraining.", exc)

        if not loaded:
            self.train_and_persist()

    def train_and_persist(self) -> Dict[str, Any]:
        """Train and persist TF-IDF + LR/RF risk ensemble and NB clause classifier."""
        texts = [item[0] for item in RISK_TRAINING_DATA]
        labels = [item[1] for item in RISK_TRAINING_DATA]

        self.risk_lr_pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, max_features=3000)),
            ("clf", LogisticRegression(C=3.0, max_iter=1000, class_weight="balanced", random_state=42)),
        ])
        self.risk_lr_pipeline.fit(texts, labels)

        self.risk_rf_pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, max_features=2000)),
            ("clf", RandomForestClassifier(n_estimators=180, class_weight="balanced", random_state=42)),
        ])
        self.risk_rf_pipeline.fit(texts, labels)

        clause_texts = [item[0] for item in CLAUSE_TRAINING_DATA]
        clause_labels = [item[1] for item in CLAUSE_TRAINING_DATA]
        self.clause_pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, max_features=2000)),
            ("clf", MultinomialNB(alpha=0.3)),
        ])
        self.clause_pipeline.fit(clause_texts, clause_labels)

        lr_acc = float(self.risk_lr_pipeline.score(texts, labels))
        rf_acc = float(self.risk_rf_pipeline.score(texts, labels))
        clause_acc = float(self.clause_pipeline.score(clause_texts, clause_labels))

        self.model_info = {
            "risk_ensemble": "TF-IDF + LogisticRegression + RandomForest",
            "clause_classifier": "TF-IDF + MultinomialNB",
            "key_sentences": "TF-IDF + Cosine TextRank Centrality",
            "legal_terms": "TF-IDF N-gram Ranker + Legal Lexicon",
            "similarity": "TF-IDF Cosine Similarity",
            "risk_classes": RISK_LABELS,
            "clause_classes": sorted(set(clause_labels)),
            "risk_train_samples": len(texts),
            "clause_train_samples": len(clause_texts),
            "risk_lr_train_accuracy": round(lr_acc, 4),
            "risk_rf_train_accuracy": round(rf_acc, 4),
            "clause_train_accuracy": round(clause_acc, 4),
            "models_dir": self.models_dir,
        }

        try:
            joblib.dump(
                {"lr": self.risk_lr_pipeline, "rf": self.risk_rf_pipeline, "meta": self.model_info},
                self.risk_model_path,
            )
            joblib.dump({"nb": self.clause_pipeline}, self.clause_model_path)
            logger.info("Trained and saved ML models to %s", self.models_dir)
        except Exception as exc:
            logger.warning("Could not persist ML models to disk: %s", exc)

        self.trained = True
        return self.model_info

    # ------------------------------------------------------------------
    # Text helpers
    # ------------------------------------------------------------------
    @staticmethod
    def split_sentences(text: str) -> List[str]:
        if not text:
            return []
        cleaned = re.sub(r"\s+", " ", text).strip()
        raw = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])", cleaned)
        sentences = [s.strip() for s in raw if len(s.strip()) >= 20]
        if not sentences:
            sentences = [line.strip() for line in text.splitlines() if len(line.strip()) >= 15]
        return sentences

    def basic_stats(self, text: str) -> Dict[str, Any]:
        words = text.split()
        sentences = self.split_sentences(text)
        paragraphs = [p for p in re.split(r"\n\s*\n", text) if p.strip()]
        chunk_count = max(1, len(paragraphs) if len(paragraphs) > 1 else math.ceil(len(words) / 180))
        return {
            "word_count": len(words),
            "sentence_count": len(sentences),
            "paragraph_count": max(1, len(paragraphs)),
            "chunk_count": chunk_count,
            "estimated_reading_time": max(1, round(len(words) / 200)) if words else 0,
            "character_count": len(text),
        }

    # ------------------------------------------------------------------
    # Risk Classification & Chart Breakdown
    # ------------------------------------------------------------------
    def predict_risk(self, text: str) -> Dict[str, Any]:
        """Predict risk level, probabilities, per-category scores, and risk factors."""
        if not text or not text.strip():
            return {
                "risk_level": "Low",
                "risk_score": 0,
                "confidence": 0.0,
                "probabilities": {"Low": 100.0, "Medium": 0.0, "High": 0.0, "Critical": 0.0},
                "category_scores": {k: 0 for k in RISK_CATEGORY_PATTERNS},
                "risk_factors": [],
                "missing_clauses": [],
                "model": self.model_info.get("risk_ensemble", "ML Ensemble"),
            }

        lower = text.lower()
        sample = text[:20000]

        # 1) ML ensemble probabilities (LR + RF)
        lr_probs = self.risk_lr_pipeline.predict_proba([sample])[0]
        rf_probs = self.risk_rf_pipeline.predict_proba([sample])[0]
        ml_probs = 0.6 * lr_probs + 0.4 * rf_probs

        # 2) Per-category risk scoring + factor extraction
        category_scores: Dict[str, int] = {}
        risk_factors: List[Dict[str, Any]] = []
        missing_clauses: List[str] = []
        signal_points = 0.0

        for cat_name, cfg in RISK_CATEGORY_PATTERNS.items():
            present = any(re.search(pat, lower, re.IGNORECASE) for pat in cfg["present_patterns"])
            mitigated = any(re.search(pat, lower, re.IGNORECASE) for pat in cfg["mitigation_patterns"])

            cat_score = 18 if present else cfg["base_missing"]
            if not present and cfg["important"]:
                missing_clauses.append(cat_name)
                risk_factors.append({
                    "category": cat_name,
                    "factor": f"Missing {cat_name.lower()} clause",
                    "severity": "medium",
                    "score": 18,
                })
                signal_points += 9

            for pat, label, weight in cfg["high_patterns"]:
                if re.search(pat, lower, re.IGNORECASE):
                    cat_score += weight
                    sev = "critical" if weight >= 35 else "high" if weight >= 24 else "medium"
                    risk_factors.append({
                        "category": cat_name,
                        "factor": label,
                        "severity": sev,
                        "score": weight,
                    })
                    signal_points += weight * 0.55

            if mitigated:
                cat_score = max(10, cat_score - 16)
                signal_points = max(0.0, signal_points - 4.0)

            category_scores[cat_name] = int(max(5, min(100, round(cat_score))))

        # 3) Combine ML expected risk score (0-100) with rule-signal risk score (0-100)
        weights = np.array([15.0, 42.0, 72.0, 95.0])
        ml_score = float(np.dot(ml_probs, weights))
        cat_values = sorted(category_scores.values(), reverse=True)
        top_cat_avg = float(np.mean(cat_values[:4])) if cat_values else 20.0
        heuristic_score = min(100.0, 0.55 * top_cat_avg + 0.45 * min(100.0, signal_points))

        # Word count adjustment (very short contracts are often incomplete)
        word_count = len(text.split())
        if word_count < 60:
            heuristic_score = min(100.0, heuristic_score + 8.0)

        risk_score = int(max(0, min(100, round(0.55 * ml_score + 0.45 * heuristic_score))))

        # Blend probabilities slightly toward calibrated score band for chart coherence
        band_prior = np.array([
            max(0.0, 1.0 - risk_score / 45.0),
            max(0.0, 1.0 - abs(risk_score - 40.0) / 30.0),
            max(0.0, 1.0 - abs(risk_score - 68.0) / 28.0),
            max(0.0, (risk_score - 62.0) / 38.0),
        ])
        if band_prior.sum() > 0:
            band_prior = band_prior / band_prior.sum()
            blended_probs = 0.6 * ml_probs + 0.4 * band_prior
        else:
            blended_probs = ml_probs
        blended_probs = blended_probs / blended_probs.sum()

        # Assign risk level label
        if risk_score >= 78:
            risk_level = "Critical"
        elif risk_score >= 56:
            risk_level = "High"
        elif risk_score >= 33:
            risk_level = "Medium"
        else:
            risk_level = "Low"

        probabilities = {
            RISK_LABELS[i]: round(float(blended_probs[i] * 100.0), 1)
            for i in range(len(RISK_LABELS))
        }
        # Normalize rounding delta so probabilities sum cleanly to 100.0
        delta = round(100.0 - sum(probabilities.values()), 1)
        probabilities[risk_level] = round(max(0.0, probabilities[risk_level] + delta), 1)

        risk_factors.sort(key=lambda r: r["score"], reverse=True)

        return {
            "risk_level": risk_level,
            "risk_score": risk_score,
            "confidence": round(float(np.max(blended_probs)), 3),
            "ml_raw_score": round(ml_score, 1),
            "probabilities": probabilities,
            "category_scores": category_scores,
            "risk_factors": risk_factors[:8],
            "risk_texts": [r["factor"] for r in risk_factors[:6]],
            "missing_clauses": missing_clauses,
            "model": self.model_info.get("risk_ensemble", "ML Ensemble"),
            "chart_data": {
                "labels": RISK_LABELS,
                "values": [probabilities[lbl] for lbl in RISK_LABELS],
                "categories": list(category_scores.keys()),
                "category_values": list(category_scores.values()),
                "overall_score": risk_score,
                "overall_level": risk_level,
            },
        }

    # ------------------------------------------------------------------
    # Clause Classification
    # ------------------------------------------------------------------
    def classify_clauses(self, text: str) -> List[Dict[str, Any]]:
        """Detect and classify legal clauses with ML probability and severity."""
        if not text or not text.strip():
            return []

        segments = [s.strip() for s in re.split(r"\n{1,2}|(?<=[.!?])\s+", text) if len(s.strip()) >= 30]
        if not segments:
            segments = [text.strip()]

        found_best: Dict[str, Dict[str, Any]] = {}
        try:
            probs_matrix = self.clause_pipeline.predict_proba(segments[:200])
            classes = list(self.clause_pipeline.classes_)
            for seg, probs in zip(segments[:200], probs_matrix):
                idx = int(np.argmax(probs))
                conf = float(probs[idx])
                clause_name = classes[idx]
                if conf >= 0.22:
                    existing = found_best.get(clause_name)
                    if not existing or conf > existing["confidence"]:
                        sev = CLAUSE_DEFAULT_SEVERITY.get(clause_name, "medium")
                        if re.search(r"unlimited|penalty|irrevocable|forfeit|waive|gross negligence", seg, re.I):
                            sev = "high"
                        found_best[clause_name] = {
                            "clause": clause_name,
                            "severity": sev,
                            "confidence": round(conf, 3),
                            "excerpt": seg[:220],
                        }
        except Exception as exc:
            logger.warning("Clause classification fallback triggered: %s", exc)

        # Ensure key detected categories also show up even if NB probability was spread
        lower = text.lower()
        for clause_name, default_sev in CLAUSE_DEFAULT_SEVERITY.items():
            key_token = clause_name.lower().split()[0]
            if clause_name not in found_best and key_token in lower:
                match = re.search(rf".{{0,50}}{re.escape(key_token)}.{{0,100}}", text, re.I)
                found_best[clause_name] = {
                    "clause": clause_name,
                    "severity": default_sev,
                    "confidence": 0.45,
                    "excerpt": (match.group(0).strip() if match else "")[:220],
                }

        results = sorted(found_best.values(), key=lambda x: ({"high": 3, "medium": 2, "low": 1}.get(x["severity"], 0), x["confidence"]), reverse=True)
        return results

    # ------------------------------------------------------------------
    # Legal Term Extraction (TF-IDF + Lexicon)
    # ------------------------------------------------------------------
    def extract_legal_terms(self, text: str, max_terms: int = 16) -> List[str]:
        if not text or not text.strip():
            return []

        lower = text.lower()
        matched_lexicon: List[Tuple[str, int]] = []
        seen = set()
        for term in LEGAL_LEXICON:
            count = len(re.findall(rf"\b{re.escape(term)}\b", lower))
            if count > 0 and term not in seen:
                matched_lexicon.append((term.title(), count * (2 if " " in term else 1)))
                seen.add(term)

        matched_lexicon.sort(key=lambda x: x[1], reverse=True)
        terms = [t for t, _ in matched_lexicon[:max_terms]]

        if len(terms) < max_terms:
            try:
                sentences = self.split_sentences(text) or [text]
                vec = TfidfVectorizer(
                    ngram_range=(1, 2),
                    stop_words="english",
                    max_features=80,
                    token_pattern=r"(?u)\b[a-zA-Z]{4,}\b",
                )
                mat = vec.fit_transform(sentences)
                scores = np.asarray(mat.sum(axis=0)).ravel()
                feature_names = vec.get_feature_names_out()
                ranked = sorted(zip(feature_names, scores), key=lambda x: x[1], reverse=True)
                for term, _ in ranked:
                    low = term.lower()
                    if low not in seen and low not in STOPWORDS:
                        terms.append(term.title())
                        seen.add(low)
                        if len(terms) >= max_terms:
                            break
            except Exception:
                tokens = [w for w in re.findall(r"\b[a-zA-Z]{5,}\b", lower) if w not in STOPWORDS]
                for w, _ in Counter(tokens).most_common(max_terms):
                    if w not in seen:
                        terms.append(w.title())
                        seen.add(w)
                        if len(terms) >= max_terms:
                            break

        return terms[:max_terms]

    # ------------------------------------------------------------------
    # Key Sentence Extraction (TF-IDF Cosine Centrality / TextRank-style)
    # ------------------------------------------------------------------
    def extract_key_sentences(self, text: str, top_k: int = 5) -> List[str]:
        sentences = self.split_sentences(text)
        if not sentences:
            return []
        if len(sentences) <= top_k:
            return sentences

        try:
            subset = sentences[:120]
            vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=2000)
            tfidf_mat = vec.fit_transform(subset)
            sim_mat = cosine_similarity(tfidf_mat)
            np.fill_diagonal(sim_mat, 0.0)
            centrality = sim_mat.sum(axis=1)
            if centrality.max() > 0:
                centrality = centrality / centrality.max()

            legal_boost = np.zeros(len(subset))
            for i, s in enumerate(subset):
                low = s.lower()
                hits = sum(1 for kw in ("shall", "must", "liability", "indemnif", "terminate", "confidential", "payment", "warranty", "governing law", "penalty", "damages", "agreement") if kw in low)
                legal_boost[i] = min(1.0, hits / 4.0)

            combined = 0.6 * centrality + 0.4 * legal_boost
            top_indices = sorted(np.argsort(combined)[::-1][:top_k].tolist())
            return [subset[i] for i in top_indices]
        except Exception:
            return sentences[:top_k]

    # ------------------------------------------------------------------
    # Obligations & Extractive Summary (for ML fallback)
    # ------------------------------------------------------------------
    def extract_obligations(self, text: str, max_items: int = 6) -> List[str]:
        sentences = self.split_sentences(text)
        obligations = []
        pattern = re.compile(r"\b(shall|must|agrees to|is required to|obligated to|responsible for|covenants to)\b", re.I)
        for s in sentences:
            if pattern.search(s) and 25 <= len(s) <= 280:
                obligations.append(s)
                if len(obligations) >= max_items:
                    break
        return obligations

    def extractive_summary(self, text: str, num_sentences: int = 4) -> str:
        key = self.extract_key_sentences(text, top_k=num_sentences)
        if not key:
            return "Insufficient text content to generate a summary."
        return " ".join(key)

    # ------------------------------------------------------------------
    # Hybrid Importance Score (0.0 - 1.0)
    # ------------------------------------------------------------------
    def compute_importance_score(
        self,
        text: str,
        risk_result: Optional[Dict[str, Any]] = None,
        clauses: Optional[List[Dict[str, Any]]] = None,
    ) -> float:
        if not text or not text.strip():
            return 0.0
        risk = risk_result or self.predict_risk(text)
        clause_list = clauses if clauses is not None else self.classify_clauses(text)
        word_count = len(text.split())
        obligations_count = len(re.findall(r"\b(shall|must|agrees to|required to)\b", text, re.I))
        monetary_count = len(re.findall(r"(?:\$|USD|EUR|INR|Rs\.?)\s*\d+|\d+\s*%", text, re.I))

        risk_component = risk["risk_score"] / 100.0
        clause_component = min(1.0, len(clause_list) / 7.0)
        length_component = min(1.0, word_count / 1200.0)
        obligation_component = min(1.0, obligations_count / 10.0)
        financial_component = min(1.0, monetary_count / 5.0)

        score = (
            0.35 * risk_component
            + 0.25 * clause_component
            + 0.15 * length_component
            + 0.15 * obligation_component
            + 0.10 * financial_component
        )
        return round(float(max(0.1, min(0.99, score))), 3)

    # ------------------------------------------------------------------
    # Document Similarity & Comparison
    # ------------------------------------------------------------------
    def compare_documents(
        self,
        text_a: str,
        text_b: str,
        name_a: str = "Document A",
        name_b: str = "Document B",
    ) -> Dict[str, Any]:
        if not text_a or not text_b:
            return {"similarity_score": 0.0, "shared_clauses": [], "unique_to_a": [], "unique_to_b": []}

        vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", max_features=3000)
        mat = vec.fit_transform([text_a[:20000], text_b[:20000]])
        sim = float(cosine_similarity(mat[0:1], mat[1:2])[0][0])

        clauses_a = {c["clause"] for c in self.classify_clauses(text_a)}
        clauses_b = {c["clause"] for c in self.classify_clauses(text_b)}
        risk_a = self.predict_risk(text_a)
        risk_b = self.predict_risk(text_b)

        return {
            "similarity_score": round(sim * 100.0, 1),
            "shared_clauses": sorted(clauses_a & clauses_b),
            "unique_to_a": sorted(clauses_a - clauses_b),
            "unique_to_b": sorted(clauses_b - clauses_a),
            "risk_comparison": {
                name_a: {"risk_level": risk_a["risk_level"], "risk_score": risk_a["risk_score"]},
                name_b: {"risk_level": risk_b["risk_level"], "risk_score": risk_b["risk_score"]},
            },
            "lower_risk_document": name_a if risk_a["risk_score"] <= risk_b["risk_score"] else name_b,
        }

    # ------------------------------------------------------------------
    # Full Document Analysis Bundle
    # ------------------------------------------------------------------
    def analyze_document(self, text: str) -> Dict[str, Any]:
        stats = self.basic_stats(text)
        risk = self.predict_risk(text)
        clauses = self.classify_clauses(text)
        legal_terms = self.extract_legal_terms(text)
        key_sentences = self.extract_key_sentences(text)
        obligations = self.extract_obligations(text)
        importance = self.compute_importance_score(text, risk, clauses)

        return {
            "basic_stats": stats,
            "risk_analysis": risk,
            "clauses": clauses,
            "legal_terms": legal_terms,
            "key_sentences": key_sentences,
            "obligations": obligations,
            "importance_score": importance,
            "extractive_summary": self.extractive_summary(text),
            "ml_models": self.model_info,
        }

    def get_status(self) -> Dict[str, Any]:
        return {
            "trained": self.trained,
            "status": "active" if self.trained else "unavailable",
            "models": self.model_info,
            "risk_model_persisted": os.path.exists(self.risk_model_path),
            "clause_model_persisted": os.path.exists(self.clause_model_path),
        }
