"""Report formatting tests using synthetic aggregate metrics."""

import io
import unittest

from parkinson.reporting import write_history, write_summary


def scores(auc=None):
    return dict(n=2, accuracy=1, balanced_accuracy=1, precision=1, recall=1,
                specificity=1, f1=1, roc_auc=auc, confusion_matrix=[[1, 0], [0, 1]])


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.stream = io.StringIO()
        self.site = dict(eval_loss=0.25, eval_acc=1, test_acc=1,
                         test_recordings=2, test_loss=0.2)
        self.selection = dict(train_loss=0.3, eval_loss=0.25, eval_acc=1)
        self.test = {"speaker": scores(), "recording": scores(0.95)}
        self.sites = {"A": self.site, "B": self.site}

    def test_pooled_centralized(self):
        row = dict(self.selection, epoch=1, A_eval_loss=0.25, A_eval_acc=1,
                   B_eval_loss=0.25, B_eval_acc=1)
        write_history(self.stream, [row], "epoch", ["A", "B"])
        write_summary(self.stream, dict(self.selection, best_epoch=1, per_site=self.sites),
                      "epoch", self.test, per_site={"A": self.test, "B": self.test})
        text = self.stream.getvalue()
        self.assertIn("A eval_loss=0.2500 eval_acc=1.0000, B eval_loss=0.2500 eval_acc=1.0000", text)
        self.assertEqual(text.count("auc=0.9500"), 3)
        self.assertEqual(text.count("auc=n/a"), 3)
        self.assertIn("both hospitals pooled", text)

    def test_federated_site_results(self):
        row = dict(self.selection, round=1, per_site=self.sites)
        write_history(self.stream, [row], "round", ["A", "B"])
        write_summary(self.stream, dict(self.selection, best_round=1, per_site=self.sites),
                      "round", self.test, per_site={"A": self.test, "B": self.test})
        text = self.stream.getvalue()
        self.assertIn("Round 1:", text)
        self.assertIn("Test A [speaker]", text)
        self.assertIn("Test B [recording]", text)
        self.assertNotIn("auc=", text)
        self.assertNotIn("both hospitals pooled", text)

    def test_missing_federated_test(self):
        write_summary(self.stream, dict(self.selection, best_round=2, test_acc=None),
                      "round", None)
        self.assertIn("best model: n/a", self.stream.getvalue())
        self.assertNotIn("Secondary metrics", self.stream.getvalue())
