from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from followup_data import load_inputs, make_folds
from gnn_common import erica
from models import Reranker
from rewire import degree_counts, swap_edges
from scoring import Scorer
from train import Batcher, TrainConfig, gold_mask, train_and_predict


def test_v2_folds_exclude_test_gold_from_training_and_validation() -> None:
    _, queries, _ = load_inputs()
    folds = make_folds(queries)
    assert sorted(np.concatenate([f.test for f in folds]).tolist()) == list(range(len(queries)))
    for fold in folds:
        assert fold.held_out == {g for i in fold.test for g in queries[i]["gold"]}
        for all_indices, clean_indices in ((fold.train, fold.clean_train), (fold.val, fold.clean_val)):
            assert clean_indices.tolist() == [i for i in all_indices if fold.held_out.isdisjoint(queries[i]["gold"])]


def test_restricted_bm25_fits_only_retained_chunks() -> None:
    scorer = Scorer.__new__(Scorer)
    scorer.chunk_clause = np.array(["a", "a", "b", "c"])
    scorer.doc_vecs = np.array([[1.0], [0.5], [0.7], [-0.2]])
    scorer.tokens = [["test"], ["example"], ["test", "example"], ["test", "test"]]
    restricted = scorer.score(["test"], exclude_clauses={"c"}, query_vecs=np.array([[1.0]]))
    full = scorer.score(["test"], query_vecs=np.array([[1.0]]))
    expected = erica.BM25(scorer.tokens[:3]).get_scores(["test"])
    np.testing.assert_allclose(restricted["dense_max"], [[1.0, 0.7]])
    np.testing.assert_allclose(restricted["dense_mean"], [[0.75, 0.7]])
    np.testing.assert_allclose(restricted["bm25_max"], [[max(expected[:2]), expected[2]]])
    assert not np.allclose(restricted["bm25_max"], full["bm25_max"][:, :2])


def test_rewire_preserves_in_out_and_unique_neighbor_degrees() -> None:
    _, _, graph = load_inputs()
    edges = {(e["source"], e["target"]) for e in graph["edges"]}
    rw_a, audit = swap_edges(edges, 101)
    rw_b, _ = swap_edges(edges, 102)
    assert rw_a == swap_edges(edges, 101)[0]
    assert rw_a != rw_b
    assert all(a != b for a, b in rw_a)
    assert audit["directed_edges_retained"] < len(edges) / 2
    assert degree_counts(rw_a) == degree_counts(rw_b) == degree_counts(edges)


def test_shared_rgcn_matches_tiled_scores_and_gradients() -> None:
    torch.manual_seed(0)
    ei = np.array([[0, 1, 1, 2, 3, 0], [2, 2, 3, 2, 1, 1]])
    et = np.array([0, 0, 0, 1, 1, 1])
    model = Reranker("rgcn", 3, hidden=4, num_relations=2, dropout=0)
    features = torch.randn(3, 5, 3, requires_grad=True)
    tiled = Batcher(ei, et, 5, 3).forward(model, features)
    sparse = Batcher(ei, et, 5, 3, 2).forward(model, features)
    torch.testing.assert_close(sparse, tiled)
    params = (features, *model.parameters())
    for csr_grad, pyg_grad in zip(torch.autograd.grad(sparse.sum(), params), torch.autograd.grad(tiled.sum(), params)):
        torch.testing.assert_close(csr_grad, pyg_grad, atol=2e-6, rtol=1e-5)


def test_eval_graph_can_add_nodes_without_changing_fit(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    cfg = TrainConfig("rgcn", "refs only", hidden=4, max_epochs=2, batch_size=2)
    x = rng.normal(size=(2, 6, 3)).astype(np.float32)
    g = gold_mask([[3], [4]], 6)
    train_ei, et = np.array([[0, 1], [1, 0]]), np.array([0, 1])
    xe = rng.normal(size=(2, 7, 3)).astype(np.float32)
    args = (cfg, 0, x, g, x, g, xe, train_ei, et, 2)
    first = train_and_predict(*args, eval_graph=(train_ei, et), cache_dir=tmp_path, shared_graph=True)
    second = train_and_predict(*args, eval_graph=(train_ei + 5, et), cache_dir=tmp_path, shared_graph=True)
    assert first["history"] == second["history"]
    assert first["eval_scores"].shape == second["eval_scores"].shape == (2, 7)
    assert not np.allclose(first["eval_scores"], second["eval_scores"])
