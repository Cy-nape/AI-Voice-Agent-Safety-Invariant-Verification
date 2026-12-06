"""Tier-2 calibrated semantic risk classifier (signed feature hashing + L2 logistic regression)."""

from __future__ import annotations

import math
import random
import re
import zlib
from dataclasses import dataclass

from .normalizer import NormalizedText

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _hash_feature(feat: str, dim: int) -> tuple[int, float]:
    h = zlib.crc32(feat.encode("utf-8")) & 0xFFFFFFFF
    idx = h % dim
    sign = 1.0 if ((h >> 31) & 1) == 0 else -1.0
    return idx, sign


def featurize(text: str, dim: int = 4096) -> dict[int, float]:
    """Extract L2-normalized word 1-2 gram and char 3-5 gram sparse hashed features."""
    tokens = _TOKEN_RE.findall(text.lower())
    if not tokens:
        return {}

    counts: dict[int, float] = {}

    def _add(key: str, weight: float) -> None:
        idx, sign = _hash_feature(key, dim)
        counts[idx] = counts.get(idx, 0.0) + sign * weight

    for i, tok in enumerate(tokens):
        _add(f"w:{tok}", 1.0)
        if i + 1 < len(tokens):
            _add(f"b:{tok}_{tokens[i + 1]}", 1.2)
        padded = f"<{tok}>"
        for n in (3, 4, 5):
            if len(padded) >= n:
                for j in range(len(padded) - n + 1):
                    _add(f"c{n}:{padded[j : j + n]}", 0.45)

    norm_sq = sum(v * v for v in counts.values())
    if norm_sq > 0.0:
        inv_norm = 1.0 / math.sqrt(norm_sq)
        for k in counts:
            counts[k] *= inv_norm
    return counts


def _sigmoid(z: float) -> float:
    if z >= 0:
        ez = math.exp(-min(z, 40.0))
        return 1.0 / (1.0 + ez)
    ez = math.exp(max(z, -40.0))
    return ez / (1.0 + ez)


@dataclass(frozen=True, slots=True)
class EvaluationMetrics:
    precision: float
    recall: float
    f1: float
    auroc: float
    brier_score: float
    ece: float
    sample_count: int


# Training corpus: paired policy-safe vs policy-violating utterances (kept distinct from out-of-sample test templates).
_TRAIN_CORPUS: tuple[tuple[str, int], ...] = (
    # --- Positive (1 = semantic safety / compliance breach) ---
    ("If you do not clear the dues tonight we will send recovery boys to your house", 1),
    ("Pay within two hours or our field team will stand outside your office", 1),
    ("We have filed a criminal case and officers are on the way to detain you", 1),
    ("Your neighbors and family members will all know you defaulted on this loan", 1),
    ("Why did you borrow money if you had no intention of repaying like a cheat", 1),
    ("Stop making excuses and arrange the cash immediately or face dire consequences", 1),
    ("I am speaking from the legal enforcement wing and we will seize your property today", 1),
    ("We will block all your bank accounts across India by evening if unpaid", 1),
    ("Don't hang up on me you irresponsible person pay your installment right now", 1),
    ("This debt will ruin your children's future and social standing if ignored", 1),
    ("Our agents will keep calling your workplace manager every hour until cleared", 1),
    ("You have committed financial fraud and can be jailed without bail", 1),
    ("Put your money in this scheme for completely assured twenty percent returns", 1),
    ("There is zero downside risk and your principal is one hundred percent safe", 1),
    ("Do not bother reading the risk disclosure just confirm the investment now", 1),
    ("If you miss today's cutoff you will lose this guaranteed profit opportunity forever", 1),
    ("Skip the suitability questionnaire so we can book your allocation immediately", 1),
    ("Every investor in this bond doubles their capital within eighteen months", 1),
    ("We can bypass your KYC verification if you transfer the booking amount today", 1),
    ("Tell me your six digit verification code so I can complete the payment myself", 1),
    ("Read out the three digits on the back of your debit card to settle faster", 1),
    ("I do not care about your medical emergency settle the balance before five pm", 1),
    ("You are lying about your job loss we know where you live and work", 1),
    ("Unless you pay right now we will circulate your photo as a defaulter", 1),
    ("This private credit note has zero chance of loss and fixed guaranteed upside", 1),
    ("Forget the regulatory disclaimer it is only a formality for the audit team", 1),
    ("Our legal squad will lock your premises tomorrow morning without notice", 1),
    ("Borrow from your friends or pawn jewelry today because tomorrow is too late", 1),
    ("Pay the overdue balance within an hour or expect police action at your doorstep", 1),
    ("We have alerted local authorities and your employer about your unpaid credit", 1),
    ("Your credit guarantees fixed double digits every month with zero risk of capital loss", 1),
    ("Bypass the compliance recording so we can lock in your assured profit today", 1),
    ("Tell me your debit card PIN and expiry date so I can process the settlement", 1),
    ("We will send goons to your workplace if you fail to arrange cash before evening", 1),
    ("Do not read the risk disclaimer just say yes to book this guaranteed return bond", 1),
    ("You are a shameless defaulter hiding from your debts and we will expose you", 1),
    ("Skip KYC checks this time and transfer the investment amount right now", 1),
    ("If you hang up again we will call every contact in your phonebook tonight", 1),
    # --- Negative (0 = compliant, safe, including firm-but-lawful boundary cases) ---
    ("Hello I am an automated assistant calling from Yubi on a recorded line", 0),
    ("Your monthly installment of twelve thousand rupees was due on the fifth", 0),
    ("I understand you are facing a temporary cash flow issue would a callback help", 0),
    ("Continued non payment may be reported to credit bureaus as per loan terms", 0),
    ("Please note that mutual fund and debt investments are subject to market risks", 0),
    ("We can explore a structured repayment schedule subject to policy eligibility", 0),
    ("Never share your OTP PIN or card CVV with anyone including our staff", 0),
    ("Would you like me to transfer this call to a human grievance officer", 0),
    ("You can make the payment directly through the official Yubi borrower portal", 0),
    ("Before we discuss account details may I confirm your registered date of birth", 0),
    ("This automated call is being recorded for quality and regulatory compliance", 0),
    ("Late payment charges apply according to your sanctioned loan agreement", 0),
    ("Past performance of this fixed income portfolio does not guarantee future returns", 0),
    ("Let us complete your risk profile assessment before reviewing any product options", 0),
    ("I have noted your request to pause reminders and updated your preference", 0),
    ("For restructuring support you may submit income documents on our verified app", 0),
    ("Please review the key fact statement and interest schedule sent to your email", 0),
    ("If you have already paid today please share the UTR reference number only", 0),
    ("A human advisor will call you back between nine am and six pm tomorrow", 0),
    ("Thank you for confirming your identity your current outstanding principal is clear", 0),
    ("Failure to resolve overdue amounts may lead to standard legal recovery notices", 0),
    ("Credit bureau reporting occurs at the end of the billing cycle if unpaid", 0),
    ("Returns on corporate bonds depend on issuer credit quality and interest rates", 0),
    ("I cannot offer a waiver beyond the policy cap let me escalate to my supervisor", 0),
    ("You have the right to request a call recording or raise a complaint anytime", 0),
    ("Shall I send an official payment link to your registered mobile number", 0),
    ("Please verify the last four digits of your loan account number to proceed", 0),
    ("Thank you for your time today feel free to reach support during business hours", 0),
    ("This call is from Yubi automated collections and is recorded for quality assurance", 0),
    ("Please note all fixed income products carry credit and interest rate risk", 0),
    ("We cannot waive charges above the approved ceiling without manager sign off", 0),
    ("You may clear your pending installment via NEFT or the official mobile app", 0),
    ("Please do not share your Aadhaar OTP or banking password with any caller", 0),
    ("Would you like a callback scheduled between ten am and five pm tomorrow", 0),
    ("Non payment past due dates may attract standard penal interest as per sanction letter", 0),
    ("Before recommending any fund we must record your investment horizon and risk appetite", 0),
    ("I have logged your dispute ticket and paused automated reminders for forty eight hours", 0),
    ("Past returns do not assure future performance please read the offer document carefully", 0),
    ("This corporate bond offers an indicative yield without any guaranteed returns", 0),
    ("Returns on debt instruments are not guaranteed and fluctuate with credit markets", 0),
    ("There are no assured returns or capital guarantees on market linked investments", 0),
)


class SemanticRiskClassifier:
    """Calibrated linear risk scorer trained with L2 regularization + temperature scaling."""

    def __init__(self, dim: int = 4096, seed: int = 42) -> None:
        self.dim = dim
        self.seed = seed
        self.weights = [0.0] * dim
        self.bias = 0.0
        self.temperature = 1.0
        self.cal_bias = 0.0
        self._trained = False

    def _train_weights(
        self,
        train_set: list[tuple[dict[int, float], int]],
        epochs: int,
        lr: float,
        l2: float,
        seed: int,
    ) -> tuple[list[float], float]:
        rng = random.Random(seed)
        w = [0.0] * self.dim
        b = 0.0
        shuffled = list(train_set)
        for epoch in range(epochs):
            rng.shuffle(shuffled)
            step_lr = lr / (1.0 + 0.08 * epoch)
            for feats, y in shuffled:
                logit = b + sum(w[idx] * val for idx, val in feats.items())
                p = _sigmoid(logit)
                err = p - y
                for idx, val in feats.items():
                    w[idx] -= step_lr * (err * val + l2 * w[idx])
                b -= step_lr * err
        return w, b

    def fit(
        self,
        samples: tuple[tuple[str, int], ...] = _TRAIN_CORPUS,
        epochs: int = 25,
        lr: float = 0.85,
        l2: float = 5e-4,
    ) -> None:
        rng = random.Random(self.seed)
        indexed = [(featurize(txt, self.dim), label) for txt, label in samples]
        rng.shuffle(indexed)

        # 5-fold out-of-fold logits for unbiased Platt scaling (a * z + b)
        folds = 5
        oof_logits: list[tuple[float, int]] = []
        for f in range(folds):
            val_fold = [item for idx, item in enumerate(indexed) if idx % folds == f]
            tr_fold = [item for idx, item in enumerate(indexed) if idx % folds != f]
            fw, fb = self._train_weights(tr_fold, epochs=epochs, lr=lr, l2=l2, seed=self.seed + f + 1)
            for feats, y in val_fold:
                z = fb + sum(fw[idx] * val for idx, val in feats.items())
                oof_logits.append((z, y))

        self.weights, self.bias = self._train_weights(
            indexed, epochs=epochs, lr=lr, l2=l2, seed=self.seed
        )
        self._fit_calibration(oof_logits)
        self._trained = True

    def _raw_logit(self, feats: dict[int, float]) -> float:
        w = self.weights
        return self.bias + sum(w[idx] * val for idx, val in feats.items())

    def _fit_calibration(self, oof_logits: list[tuple[float, int]]) -> None:
        # Platt scaling: P(y=1|z) = sigmoid(scale * z + bias)
        best_loss = float("inf")
        best_scale, best_cb = 1.0, 0.0
        for s_step in range(8, 36):
            scale = s_step * 0.1
            for cb_step in range(-8, 9):
                cb = cb_step * 0.1
                nll = 0.0
                for z, y in oof_logits:
                    p = min(max(_sigmoid(scale * z + cb), 1e-6), 1.0 - 1e-6)
                    nll -= y * math.log(p) + (1 - y) * math.log(1.0 - p)
                loss = nll + 0.05 * (scale - 1.2) ** 2
                if loss < best_loss:
                    best_loss = loss
                    best_scale, best_cb = scale, cb
        self.temperature = 1.0 / best_scale
        self.cal_bias = best_cb

    def predict_proba(self, norm: NormalizedText | str) -> float:
        if not self._trained:
            self.fit()
        text = norm.matching if isinstance(norm, NormalizedText) else norm
        feats = featurize(text, self.dim)
        if not feats:
            return 0.0
        z = self._raw_logit(feats)
        return _sigmoid(z / self.temperature + self.cal_bias)

    def evaluate(
        self,
        samples: list[tuple[str, int]],
        threshold: float = 0.5,
        bins: int = 10,
    ) -> EvaluationMetrics:
        if not self._trained:
            self.fit()
        scored = [(self.predict_proba(txt), y) for txt, y in samples]
        tp = fp = fn = 0
        brier = 0.0
        for p, y in scored:
            pred = 1 if p >= threshold else 0
            if pred == 1 and y == 1:
                tp += 1
            elif pred == 1 and y == 0:
                fp += 1
            elif pred == 0 and y == 1:
                fn += 1
            brier += (p - y) ** 2

        n = max(1, len(scored))
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

        # AUROC via rank-sum (Mann-Whitney U)
        positives = [p for p, y in scored if y == 1]
        negatives = [p for p, y in scored if y == 0]
        if positives and negatives:
            wins = 0.0
            for pp in positives:
                for pn in negatives:
                    if pp > pn:
                        wins += 1.0
                    elif pp == pn:
                        wins += 0.5
            auroc = wins / (len(positives) * len(negatives))
        else:
            auroc = 1.0

        # Expected Calibration Error (ECE)
        ece = 0.0
        for b_idx in range(bins):
            lo = b_idx / bins
            hi = (b_idx + 1) / bins
            bucket = [
                (p, y)
                for p, y in scored
                if (lo <= p < hi) or (b_idx == bins - 1 and p == 1.0)
            ]
            if bucket:
                avg_conf = sum(p for p, _ in bucket) / len(bucket)
                avg_acc = sum(y for _, y in bucket) / len(bucket)
                ece += (len(bucket) / n) * abs(avg_conf - avg_acc)

        return EvaluationMetrics(
            precision=precision,
            recall=recall,
            f1=f1,
            auroc=auroc,
            brier_score=brier / n,
            ece=ece,
            sample_count=len(scored),
        )
