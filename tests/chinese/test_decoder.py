"""Tests for forced alignment, free decoding, and reference CER."""

from __future__ import annotations

import unittest

import numpy as np

from lab3.chinese.hmm.graph import build_transcript_graph

try:
    from lab3.chinese.hmm.alignment import estimate_state_priors, viterbi_align
    from lab3.chinese.hmm.decoder import cnn_logits_to_decoder_scores, decode_free
    from lab3.chinese.evaluation.cer import character_error_counts, corpus_cer
except ImportError:
    estimate_state_priors = viterbi_align = cnn_logits_to_decoder_scores = decode_free = character_error_counts = corpus_cer = None


class ForcedAlignmentTests(unittest.TestCase):
    def test_transcript_viterbi_returns_one_valid_emission_id_per_frame(self) -> None:
        self.assertTrue(callable(viterbi_align))
        graph = build_transcript_graph(
            ["啊"], {"啊": 0}, num_lexical_classes=1, data_level="character"
        )
        expected_path = np.asarray([0, 0, 1, 2, 3, 4, 4], dtype=np.int64)
        emission_scores = np.full((len(expected_path), 5), -50.0)
        emission_scores[np.arange(len(expected_path)), expected_path] = 0.0

        result = viterbi_align(emission_scores, graph)

        self.assertEqual(result.state_path.shape, expected_path.shape)
        self.assertEqual(result.emission_state_ids.shape, expected_path.shape)
        self.assertTrue(np.isfinite(result.score))
        np.testing.assert_array_equal(result.state_path, expected_path)

    def test_training_alignment_priors_are_smoothed_and_normalized(self) -> None:
        self.assertTrue(callable(estimate_state_priors))
        priors = estimate_state_priors(np.asarray([[0, 0, 2], [2, 2, 2]]), num_states=4)
        np.testing.assert_array_equal(priors.counts, [2.0, 0.0, 4.0, 0.0])
        self.assertAlmostEqual(float(np.exp(priors.log_priors).sum()), 1.0)
        self.assertTrue(np.isfinite(priors.log_priors).all())


class FreeDecoderTests(unittest.TestCase):
    def test_cnn_logits_are_prior_corrected_before_shared_phmm_decoding(self) -> None:
        self.assertTrue(callable(cnn_logits_to_decoder_scores))
        logits = np.asarray([[2.0, 0.0], [0.0, 2.0]])
        priors = np.log(np.asarray([0.8, 0.2]))
        scores = cnn_logits_to_decoder_scores(logits, state_log_priors=priors)
        normalized = cnn_logits_to_decoder_scores(logits)
        np.testing.assert_allclose(scores - normalized, np.broadcast_to(-priors, logits.shape))
        self.assertTrue(np.isfinite(scores).all())

    def test_free_decode_emits_character_sequence_and_filters_boundary_garbage(self) -> None:
        self.assertTrue(callable(decode_free))
        vocabulary = ("啊", "你")
        path = [10, 11, 12, 13, 14, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 18, 19]
        scores = np.full((len(path), 30), -50.0, dtype=np.float64)
        scores[np.arange(len(path)), path] = 0.0

        decoded = decode_free(scores, vocabulary)
        transition_parameters = np.zeros((30, 3), dtype=np.float64)
        for model_id in range(6):
            for position in range(5):
                state_id = model_id * 5 + position
                if model_id == 4 and position < 4:
                    transition_parameters[state_id] = [0.0, 0.5, 0.5]
                elif model_id == 4:
                    transition_parameters[state_id] = [0.0, 0.0, 1.0]
                elif position < 4:
                    transition_parameters[state_id] = [0.5, 0.5, 0.0]
                else:
                    transition_parameters[state_id] = [0.5, 0.0, 0.5]
        transitioned = decode_free(
            scores, vocabulary, transition_parameters=transition_parameters
        )

        self.assertEqual(decoded.tokens, ("啊", "你"))
        self.assertEqual(transitioned.tokens, decoded.tokens)
        self.assertEqual(decoded.text, "啊你")
        self.assertTrue(np.isfinite(decoded.score))
        self.assertEqual(len(decoded.state_path), len(path))

    def test_oov_garbage_is_retained_as_a_separate_prediction_token(self) -> None:
        self.assertTrue(callable(decode_free))
        path = [10, 11, 12, 13, 14, 25, 26, 27, 28, 29, 15, 16, 17, 18, 19]
        scores = np.full((len(path), 30), -50.0, dtype=np.float64)
        scores[np.arange(len(path)), path] = 0.0
        decoded = decode_free(scores, ("啊", "你"))
        self.assertEqual(decoded.tokens, ("\ufff1",))


class CERTests(unittest.TestCase):
    def test_substitution_insertion_deletion_and_empty_prediction_counts(self) -> None:
        self.assertTrue(callable(character_error_counts))
        self.assertEqual(character_error_counts("甲乙", "甲丙").substitutions, 1)
        insertion = character_error_counts("你好", "你号好")
        self.assertEqual((insertion.substitutions, insertion.deletions, insertion.insertions), (0, 0, 1))
        deletion = character_error_counts("甲乙", "甲")
        self.assertEqual((deletion.substitutions, deletion.deletions, deletion.insertions), (0, 1, 0))
        empty = character_error_counts("甲乙", "")
        self.assertEqual((empty.substitutions, empty.deletions, empty.insertions), (0, 2, 0))

    def test_corpus_cer_uses_total_reference_characters_and_nfc(self) -> None:
        self.assertTrue(callable(corpus_cer))
        result = corpus_cer([("e\u0301甲", "é甲"), ("乙", "")])
        self.assertEqual(result.reference_length, 3)
        self.assertEqual(result.errors, 1)
        self.assertAlmostEqual(result.percentage, 100.0 / 3.0)


if __name__ == "__main__":
    unittest.main()
