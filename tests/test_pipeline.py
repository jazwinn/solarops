"""Unit + integration tests.

Coverage: seed data physics, reference docs, feature engineering,
training/MLflow logging, SHAP explanation shapes, document chunking, Pinecone
ingestion and retrieval. Every test runs offline against temp directories;
Pinecone and embeddings are replaced by the behavioural fakes in conftest.py.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from core.settings import Settings
from ml_pipeline.features import (
    ENGINEERED_FEATURES,
    RAW_NUMERIC_FEATURES,
    TARGET,
    PVFeatureEngineer,
    compute_engineered_features,
)
from ml_pipeline.inference import FaultPrediction, FaultPredictor, _normalise_shap
from ml_pipeline.train import train
from scripts.seed_data import FAULT_CLASSES, INVERTER_MODELS, generate_telemetry, write_reference_docs

# ----------------------------------------------------------------------------
# Fixtures
# ----------------------------------------------------------------------------


@pytest.fixture(scope="module")
def telemetry() -> pd.DataFrame:
    return generate_telemetry(n_rows=1500, seed=7)


@pytest.fixture(scope="module")
def tmp_settings(tmp_path_factory: pytest.TempPathFactory) -> Settings:
    root = tmp_path_factory.mktemp("solarops")
    return Settings(
        data_dir=root / "data",
        artifacts_dir=root / "artifacts",
        mlflow_tracking_uri=f"sqlite:///{(root / 'mlflow.db').as_posix()}",
        mlflow_artifact_location=(root / "mlruns").as_uri(),
        mlflow_experiment_name="test-experiment",
        _env_file=None,  # type: ignore[call-arg]
    )


@pytest.fixture(scope="module")
def trained(tmp_settings: Settings, telemetry: pd.DataFrame) -> dict:
    tmp_settings.raw_data_dir.mkdir(parents=True, exist_ok=True)
    telemetry.to_csv(tmp_settings.telemetry_csv, index=False)
    return train(cv_folds=3, quick=True, settings=tmp_settings)


@pytest.fixture(scope="module")
def predictor(trained: dict, tmp_settings: Settings) -> FaultPredictor:
    return FaultPredictor.from_path(tmp_settings.model_path)


# ----------------------------------------------------------------------------
# Phase 1: seed data
# ----------------------------------------------------------------------------


class TestSeedData:
    EXPECTED_COLUMNS = [
        "string_id", "inverter_model", "irradiance_wm2", "ambient_temp_c", "module_temp_c",
        "v_mp_v", "i_mp_a", "v_oc_v", "i_sc_a", "panel_age_years", "fault_label",
    ]

    def test_schema_and_classes(self, telemetry: pd.DataFrame) -> None:
        assert list(telemetry.columns) == self.EXPECTED_COLUMNS
        assert len(telemetry) == 1500
        assert set(telemetry[TARGET]) == set(FAULT_CLASSES)
        assert not telemetry.isna().any().any()
        assert set(telemetry["inverter_model"]) <= set(INVERTER_MODELS)

    def test_reproducible(self) -> None:
        pd.testing.assert_frame_equal(generate_telemetry(200, seed=1), generate_telemetry(200, seed=1))

    def test_physical_bounds(self, telemetry: pd.DataFrame) -> None:
        assert (telemetry["i_mp_a"] >= 0).all() and (telemetry["i_sc_a"] >= 0).all()
        assert telemetry["irradiance_wm2"].between(100, 1250).all()
        assert telemetry["panel_age_years"].between(0, 15).all()
        # Vmp can never meaningfully exceed Voc (allow instrument noise).
        assert (telemetry["v_mp_v"] <= telemetry["v_oc_v"] * 1.03).all()
        # Strings stay within the 1500 V max DC input rating.
        assert telemetry["v_oc_v"].max() < 1500

    def test_fault_signatures(self, telemetry: pd.DataFrame) -> None:
        feats = pd.concat([telemetry, compute_engineered_features(telemetry)], axis=1)
        by = feats.groupby(TARGET)
        normal = by.get_group("Normal")
        # Open circuit: essentially no current.
        assert by.get_group("Open_Circuit")["i_mp_a"].max() < 0.6
        # Shading: bypass diodes drop Vmp/Voc well below healthy.
        assert by.get_group("Partial_Shading")["voltage_ratio"].median() < normal["voltage_ratio"].median() - 0.03
        # Hotspot: hotter per unit irradiance than healthy strings.
        assert (
            by.get_group("Hotspot_Degradation")["thermal_per_irradiance"].median()
            > normal["thermal_per_irradiance"].median()
        )
        # Line-to-line: lower Voc than a healthy string on the same inverter model.
        for model in INVERTER_MODELS:
            ll = feats[(feats[TARGET] == "Line_to_Line_Fault") & (feats["inverter_model"] == model)]
            ok = feats[(feats[TARGET] == "Normal") & (feats["inverter_model"] == model)]
            if len(ll) and len(ok):
                assert ll["v_oc_v"].median() < ok["v_oc_v"].median() * 0.93

    def test_reference_docs(self, tmp_path: Path) -> None:
        paths = write_reference_docs(tmp_path)
        assert {p.name for p in paths} == {
            "iec_62446_safety_and_testing.md",
            "inverter_fault_manual_sun2000.md",
            "pv_module_warranty_terms.md",
        }
        for path in paths:
            text = path.read_text(encoding="utf-8")
            assert text.startswith("---\n")
            for key in ("doc_id:", "doc_type:", "citation_prefix:"):
                assert key in text.split("---")[1]
            assert re.search(r"^### \d+\.\d+ ", text, flags=re.M), "numbered subsections required for citations"
            assert re.search(r"^\|---", text, flags=re.M), "markdown tables required"
        iec = (tmp_path / "iec_62446_safety_and_testing.md").read_text(encoding="utf-8")
        assert "Greater than 15 C" in iec and "Greater than 25 C" in iec
        assert "0.55 percent" in (tmp_path / "pv_module_warranty_terms.md").read_text(encoding="utf-8")


# ----------------------------------------------------------------------------
# Phase 2: feature engineering
# ----------------------------------------------------------------------------


def _row(**overrides: float | str) -> dict:
    base = {
        "string_id": "INV01-S01", "inverter_model": "SUN2000-215KTL-H3",
        "irradiance_wm2": 800.0, "ambient_temp_c": 25.0, "module_temp_c": 45.0,
        "v_mp_v": 1100.0, "i_mp_a": 10.0, "v_oc_v": 1350.0, "i_sc_a": 11.0, "panel_age_years": 5.0,
    }
    base.update(overrides)
    return base


class TestFeatures:
    def test_engineered_values(self) -> None:
        out = compute_engineered_features(pd.DataFrame([_row()])).iloc[0]
        assert out["power_actual_w"] == pytest.approx(11_000.0)
        assert out["irradiance_normalized_power"] == pytest.approx(11_000.0 / 800.0, rel=1e-6)
        assert out["voltage_ratio"] == pytest.approx(1100.0 / 1350.0, rel=1e-6)
        assert out["current_ratio"] == pytest.approx(10.0 / 11.0, rel=1e-6)
        assert out["thermal_delta_c"] == pytest.approx(20.0)
        assert out["thermal_per_irradiance"] == pytest.approx(20.0 / 800.0, rel=1e-6)

    def test_transformer_output_and_names(self, telemetry: pd.DataFrame) -> None:
        fe = PVFeatureEngineer().fit(telemetry)
        out = fe.transform(telemetry)
        expected = RAW_NUMERIC_FEATURES + ENGINEERED_FEATURES + [f"inv__{m}" for m in sorted(INVERTER_MODELS)]
        assert list(out.columns) == expected == list(fe.get_feature_names_out())
        assert np.isfinite(out.to_numpy()).all()
        assert (out.filter(like="inv__").sum(axis=1) == 1).all()

    def test_zero_denominators_are_finite(self) -> None:
        df = pd.DataFrame([_row(irradiance_wm2=0.0, v_oc_v=0.0, i_sc_a=0.0, i_mp_a=0.0)])
        out = PVFeatureEngineer().fit(df).transform(df)
        assert np.isfinite(out.to_numpy()).all()

    def test_unknown_inverter_encodes_zero(self, telemetry: pd.DataFrame) -> None:
        fe = PVFeatureEngineer().fit(telemetry)
        out = fe.transform(pd.DataFrame([_row(inverter_model="UNKNOWN-9000")]))
        assert out.filter(like="inv__").to_numpy().sum() == 0

    def test_missing_column_raises(self) -> None:
        df = pd.DataFrame([_row()]).drop(columns=["v_oc_v"])
        with pytest.raises(ValueError, match="v_oc_v"):
            PVFeatureEngineer().fit(df)

    def test_rejects_non_dataframe(self) -> None:
        with pytest.raises(TypeError):
            PVFeatureEngineer().fit(np.zeros((2, 8)))


# ----------------------------------------------------------------------------
# Phase 2: training + MLflow
# ----------------------------------------------------------------------------


class TestTraining:
    def test_artifacts_written(self, trained: dict, tmp_settings: Settings) -> None:
        assert tmp_settings.model_path.exists()
        meta = json.loads(tmp_settings.model_metadata_path.read_text())
        assert set(meta["classes"]) == set(FAULT_CLASSES)
        assert meta["model_family"] in {"HistGradientBoostingClassifier", "RandomForestClassifier"}
        assert meta["metrics"]["cv_macro_f1"] > 0.80
        assert meta["metrics"]["test_macro_f1"] > 0.80

    def test_mlflow_run_logged(self, trained: dict, tmp_settings: Settings) -> None:
        client = mlflow.MlflowClient(tracking_uri=tmp_settings.mlflow_tracking_uri)
        run = client.get_run(trained["mlflow_run_id"])
        for key in ("cv_macro_f1", "cv_weighted_f1", "test_macro_f1", "test_weighted_f1"):
            assert key in run.data.metrics
        for cls in FAULT_CLASSES:
            assert f"test_precision__{cls}" in run.data.metrics
            assert f"test_recall__{cls}" in run.data.metrics
        assert "model_family" in run.data.params
        artifacts = {a.path for a in client.list_artifacts(run.info.run_id, "evaluation")}
        assert "evaluation/confusion_matrix.csv" in artifacts
        logged_models = mlflow.search_logged_models(experiment_ids=[run.info.experiment_id], output_format="list")
        assert any(m.source_run_id == run.info.run_id for m in logged_models)


# ----------------------------------------------------------------------------
# Phase 2: inference + SHAP
# ----------------------------------------------------------------------------


class TestInference:
    def test_single_prediction_contract(self, predictor: FaultPredictor, telemetry: pd.DataFrame) -> None:
        row = telemetry.drop(columns=[TARGET]).iloc[0].to_dict()
        pred = predictor.predict(row)[0]
        assert isinstance(pred, FaultPrediction)
        assert pred.predicted_fault in FAULT_CLASSES
        assert set(pred.class_probabilities) == set(FAULT_CLASSES)
        assert sum(pred.class_probabilities.values()) == pytest.approx(1.0, abs=1e-3)
        assert pred.confidence == pytest.approx(max(pred.class_probabilities.values()))
        assert pred.latency_ms is not None and pred.latency_ms > 0

    def test_top_drivers_shape_and_order(self, predictor: FaultPredictor, telemetry: pd.DataFrame) -> None:
        preds = predictor.predict(telemetry.drop(columns=[TARGET]).head(10))
        assert len(preds) == 10
        for p in preds:
            assert len(p.top_drivers) == 3
            mags = [d.magnitude for d in p.top_drivers]
            assert mags == sorted(mags, reverse=True)
            for d in p.top_drivers:
                assert d.feature in predictor.feature_names
                assert d.direction == ("increases" if d.shap_value >= 0 else "decreases")
                assert d.magnitude == pytest.approx(abs(d.shap_value))

    def test_shap_additivity(self, predictor: FaultPredictor, telemetry: pd.DataFrame) -> None:
        """SHAP values + base value must reconstruct the model's raw output."""
        X = predictor.preprocessor.transform(telemetry.drop(columns=[TARGET]).head(20))
        shap_arr = _normalise_shap(
            predictor.explainer.shap_values(X), len(X), len(predictor.feature_names), len(predictor.classes)
        )
        base = np.asarray(predictor.explainer.expected_value).reshape(-1)
        reconstructed = shap_arr.sum(axis=1) + base
        clf = predictor.classifier
        raw = clf.decision_function(X) if hasattr(clf, "decision_function") else clf.predict_proba(X)
        np.testing.assert_allclose(reconstructed, raw, atol=1e-3)

    def test_predicts_clear_open_circuit(self, predictor: FaultPredictor) -> None:
        pred = predictor.predict(_row(i_mp_a=0.02, i_sc_a=0.05, v_mp_v=1340.0))[0]
        assert pred.predicted_fault == "Open_Circuit"

    def test_random_forest_explainer(self, telemetry: pd.DataFrame) -> None:
        pipe = Pipeline(
            [("features", PVFeatureEngineer()), ("scaler", StandardScaler()),
             ("clf", RandomForestClassifier(n_estimators=20, max_depth=6, random_state=0))]
        ).set_output(transform="pandas")
        pipe.fit(telemetry.drop(columns=[TARGET]), telemetry[TARGET])
        preds = FaultPredictor(pipe).predict(telemetry.drop(columns=[TARGET]).head(4))
        assert len(preds) == 4 and all(len(p.top_drivers) == 3 for p in preds)
        assert preds[0].explanation_units == "probability"


@pytest.mark.parametrize(
    "layout", ["list", "n_f_k", "n_k_f"],
)
def test_normalise_shap_layouts(layout: str) -> None:
    n, f, k = 4, 6, 5
    ref = np.random.default_rng(0).normal(size=(n, f, k))
    raw = {
        "list": [ref[..., c] for c in range(k)],
        "n_f_k": ref,
        "n_k_f": np.transpose(ref, (0, 2, 1)),
    }[layout]
    np.testing.assert_allclose(_normalise_shap(raw, n, f, k), ref)


# ----------------------------------------------------------------------------
# Phase 3: chunker
# ----------------------------------------------------------------------------

from rag_pipeline import clients as rag_clients  # noqa: E402
from rag_pipeline.chunker import (  # noqa: E402
    Chunk,
    chunk_directory,
    chunk_markdown,
    parse_front_matter,
    pdf_text_to_markdown,
)
from rag_pipeline.ingest import ingest, upsert_chunks  # noqa: E402
from rag_pipeline.retriever import build_filter, retrieve_docs  # noqa: E402
from scripts.reference_docs import REFERENCE_DOCS  # noqa: E402
from tests.conftest import FAKE_DIM, FakeEmbedder, FakeIndex, FakePineconeClient  # noqa: E402

CITATION_RE = re.compile(r"^(IEC 62446-1|SUN2000 Manual|PV Module Warranty) Sec \d+(\.\d+)*$")


def _source_tables(text: str) -> list[str]:
    """Every contiguous run of '|' lines in a document = one table."""
    return [m.group(0).strip() for m in re.finditer(r"(?:^\|.*\n?)+", text, flags=re.M)]


@pytest.fixture(scope="module")
def doc_chunks(tmp_path_factory: pytest.TempPathFactory) -> list[Chunk]:
    docs = tmp_path_factory.mktemp("docs")
    write_reference_docs(docs)
    return chunk_directory(docs)


class TestChunker:
    def test_metadata_on_every_chunk(self, doc_chunks: list[Chunk]) -> None:
        assert {c.metadata.doc_type for c in doc_chunks} == {"standard", "manual", "warranty"}
        assert len({c.chunk_id for c in doc_chunks}) == len(doc_chunks), "chunk ids must be unique"
        for c in doc_chunks:
            m = c.metadata
            assert m.doc_id and m.section_id and m.section_title and m.source_file.endswith(".md")
            assert CITATION_RE.match(m.source_citation), m.source_citation
            assert m.source_citation.endswith(f"Sec {m.section_id}")
            assert c.text.startswith(f"[{m.source_citation} | ")
            assert c.chunk_id.isascii()

    def test_every_table_is_one_intact_chunk(self, doc_chunks: list[Chunk]) -> None:
        tables = [t for text in REFERENCE_DOCS.values() for t in _source_tables(text)]
        table_chunks = [c for c in doc_chunks if c.metadata.content_type == "table"]
        assert len(table_chunks) == len(tables) == 14
        for table in tables:
            holders = [c for c in doc_chunks if table in c.text]
            assert len(holders) == 1 and holders[0].metadata.content_type == "table"
        for c in doc_chunks:
            if c.metadata.content_type == "prose":
                assert "|---" not in c.text

    def test_hotspot_table_keeps_header_and_caption(self, doc_chunks: list[Chunk]) -> None:
        sec = [c for c in doc_chunks if c.metadata.source_citation == "IEC 62446-1 Sec 7.2"]
        assert len(sec) == 1
        text = sec[0].text
        assert "| Thermal delta (delta T) | Severity class | Required action |" in text
        assert "Greater than 25 C" in text and "Greater than 15 C" in text
        assert "Thermal delta is measured" in text  # caption folded in
        assert "7 Infrared Thermographic Inspection > 7.2" in sec[0].metadata.section_path

    def test_unnumbered_preamble_not_chunked(self, doc_chunks: list[Chunk]) -> None:
        assert not any("Synthetic field guide" in c.text for c in doc_chunks)
        assert not any("Illustrative service manual" in c.text for c in doc_chunks)

    def test_long_prose_splits_but_tables_never_do(self) -> None:
        paras = "\n\n".join(f"Paragraph {i} " + "lorem ipsum " * 30 for i in range(8))
        table = "| a | b |\n|---|---|\n" + "\n".join(f"| row{i} | {'x' * 40} |" for i in range(60))
        doc = (
            "---\ndoc_id: t\ndoc_type: manual\ncitation_prefix: Test\n---\n"
            f"## 1 Long\n\n{paras}\n\n## 2 Big table\n\nLead-in.\n\n{table}\n"
        )
        chunks = chunk_markdown(doc, max_chars=800)
        prose = [c for c in chunks if c.metadata.section_id == "1"]
        assert len(prose) > 1 and all(c.metadata.content_type == "prose" for c in prose)
        assert [c.metadata.chunk_index for c in prose] == list(range(len(prose)))
        big = [c for c in chunks if c.metadata.section_id == "2"]
        assert len(big) == 1 and len(big[0].text) > 800 and table in big[0].text

    def test_headings_inside_code_fences_ignored(self) -> None:
        doc = "---\ndoc_id: t\ndoc_type: manual\ncitation_prefix: T\n---\n## 1 Real\n\n```\n## 9 Fake\n```\n"
        assert {c.metadata.section_id for c in chunk_markdown(doc)} == {"1"}

    @pytest.mark.parametrize(
        "doc, match",
        [
            ("## 1 No front matter\n", "front-matter"),
            ("---\ndoc_id: x\ndoc_type: blog\ncitation_prefix: X\n---\n", "doc_type"),
            ("---\ndoc_id: x\ndoc_type: manual\n---\n", "citation_prefix"),
        ],
    )
    def test_front_matter_validation(self, doc: str, match: str) -> None:
        with pytest.raises(ValueError, match=match):
            parse_front_matter(doc)

    def test_pdf_heading_promotion(self) -> None:
        md = pdf_text_to_markdown("7 Infrared Inspection\nbody text.\n7.2 Hotspot classification\nmore. 5.2 is a ref.")
        assert "## 7 Infrared Inspection" in md and "### 7.2 Hotspot classification" in md
        assert "more. 5.2 is a ref." in md


# ----------------------------------------------------------------------------
# Phase 3: ingest + retrieval (fake Pinecone / embeddings)
# ----------------------------------------------------------------------------


@pytest.fixture
def rag_settings(tmp_path: Path) -> Settings:
    s = Settings(
        data_dir=tmp_path / "data", embedding_dimension=None, pinecone_index_name="test-idx",
        pinecone_namespace="ns", upsert_batch_size=10, _env_file=None,  # type: ignore[call-arg]
    )
    write_reference_docs(s.docs_dir)
    return s


@pytest.fixture
def loaded_index(rag_settings: Settings, fake_pinecone: FakePineconeClient, fake_embedder: FakeEmbedder) -> FakeIndex:
    ingest(rag_settings, pinecone_client=fake_pinecone, embedder=fake_embedder)
    return fake_pinecone.Index("test-idx")


class TestIngest:
    def test_creates_serverless_cosine_index(self, rag_settings: Settings, fake_pinecone: FakePineconeClient,
                                             fake_embedder: FakeEmbedder) -> None:
        summary = ingest(rag_settings, pinecone_client=fake_pinecone, embedder=fake_embedder)
        (call,) = fake_pinecone.create_calls
        assert call["metric"] == "cosine" and call["dimension"] == FAKE_DIM
        assert call["spec"].cloud == "aws" and call["spec"].region == "us-east-1"
        n_chunks = len(chunk_directory(rag_settings.docs_dir))
        index = fake_pinecone.Index("test-idx")
        assert summary["upserted"] == n_chunks == index.count("ns")
        assert index.upsert_calls == -(-n_chunks // 10)  # batched by upsert_batch_size

    def test_records_carry_text_and_metadata(self, loaded_index: FakeIndex) -> None:
        for rec in loaded_index.namespaces["ns"].values():
            meta = rec["metadata"]
            assert {"text", "doc_id", "doc_type", "section_id", "section_title", "source_citation"} <= meta.keys()
            assert all(isinstance(v, (str, int)) for v in meta.values()), "Pinecone metadata must be flat"

    def test_reingest_is_idempotent_and_drops_stale(self, rag_settings: Settings, fake_pinecone: FakePineconeClient,
                                                    fake_embedder: FakeEmbedder, loaded_index: FakeIndex) -> None:
        before = loaded_index.count("ns")
        stale = {"id": "iec_62446_safety_and_testing::sec-99::0", "values": [0.0] * FAKE_DIM,
                 "metadata": {"doc_id": "iec_62446_safety_and_testing", "text": "old", "source_citation": "x"}}
        loaded_index.upsert(vectors=[stale], namespace="ns")
        ingest(rag_settings, pinecone_client=fake_pinecone, embedder=fake_embedder)
        assert loaded_index.count("ns") == before
        assert stale["id"] not in loaded_index.namespaces["ns"]

    def test_reset_recreates_index(self, rag_settings: Settings, fake_pinecone: FakePineconeClient,
                                   fake_embedder: FakeEmbedder, loaded_index: FakeIndex) -> None:
        summary = ingest(rag_settings, reset=True, pinecone_client=fake_pinecone, embedder=fake_embedder)
        assert fake_pinecone.deleted == ["test-idx"] and len(fake_pinecone.create_calls) == 2
        assert fake_pinecone.Index("test-idx") is not loaded_index
        assert summary["upserted"] == fake_pinecone.Index("test-idx").count("ns")

    def test_dimension_auto_detected(self, rag_settings: Settings, fake_pinecone: FakePineconeClient) -> None:
        summary = ingest(rag_settings, pinecone_client=fake_pinecone, embedder=FakeEmbedder(dim=384))
        assert summary["dimension"] == 384 == fake_pinecone.create_calls[0]["dimension"]

    def test_model_change_requires_reset(self, rag_settings: Settings, fake_pinecone: FakePineconeClient,
                                         loaded_index: FakeIndex) -> None:
        """Index built with a 512-d model; switching to a 384-d model must fail loudly."""
        with pytest.raises(ValueError, match="--reset"):
            ingest(rag_settings, pinecone_client=fake_pinecone, embedder=FakeEmbedder(dim=384))
        summary = ingest(rag_settings, reset=True, pinecone_client=fake_pinecone, embedder=FakeEmbedder(dim=384))
        assert summary["dimension"] == 384

    def test_explicit_dimension_must_match_model(self, rag_settings: Settings,
                                                 fake_pinecone: FakePineconeClient) -> None:
        wrong = rag_settings.model_copy(update={"embedding_dimension": 1536})
        with pytest.raises(ValueError, match="EMBEDDING_DIMENSION=1536"):
            ingest(wrong, pinecone_client=fake_pinecone, embedder=FakeEmbedder())
        assert fake_pinecone.create_calls == [], "no index may be created with a wrong dimension"

    def test_embedder_count_mismatch_raises(self, doc_chunks: list[Chunk]) -> None:
        class Broken(FakeEmbedder):
            def embed_documents(self, texts: list[str]) -> list[list[float]]:
                return super().embed_documents(texts)[:-1]

        with pytest.raises(RuntimeError, match="vectors"):
            upsert_chunks(doc_chunks, FakeIndex(FAKE_DIM), Broken(), "ns")


class TestRetriever:
    def _search(self, index: FakeIndex, embedder: FakeEmbedder, query: str, **kw: Any) -> list:
        kw.setdefault("min_score", 0.0)
        return retrieve_docs(query, index=index, embedder=embedder, namespace="ns", **kw)

    def test_finds_hotspot_threshold_section(self, loaded_index: FakeIndex, fake_embedder: FakeEmbedder) -> None:
        hits = self._search(loaded_index, fake_embedder, "hotspot thermal delta severity class required action")
        assert len(hits) == 4
        assert hits[0].source_citation == "IEC 62446-1 Sec 7.2"
        assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)

    def test_doc_type_filter(self, loaded_index: FakeIndex, fake_embedder: FakeEmbedder) -> None:
        hits = self._search(loaded_index, fake_embedder, "hotspot eligibility thermal delta claim", doc_types=["warranty"])
        assert hits and all(h.doc_type == "warranty" for h in hits)
        assert "PV Module Warranty Sec 4.1" in {h.source_citation for h in hits}
        assert loaded_index.query_calls[-1]["filter"] == {"doc_type": {"$in": ["warranty"]}}

    def test_score_threshold_drops_weak_matches(self, loaded_index: FakeIndex, fake_embedder: FakeEmbedder) -> None:
        assert self._search(loaded_index, fake_embedder, "insulation resistance", min_score=0.999) == []
        loose = self._search(loaded_index, fake_embedder, "insulation resistance", min_score=0.0)
        assert len(loose) == 4 and loose[1].score > loose[2].score
        tight = self._search(loaded_index, fake_embedder, "insulation resistance", min_score=loose[1].score)
        assert [h.chunk_id for h in tight] == [h.chunk_id for h in loose[:2]]

    def test_top_k_and_empty_query(self, loaded_index: FakeIndex, fake_embedder: FakeEmbedder) -> None:
        assert len(self._search(loaded_index, fake_embedder, "arc fault recovery", top_k=2)) == 2
        n_calls = len(loaded_index.query_calls)
        assert self._search(loaded_index, fake_embedder, "   ") == []
        assert len(loaded_index.query_calls) == n_calls, "blank query must not hit Pinecone"
        with pytest.raises(ValueError):
            self._search(loaded_index, fake_embedder, "x", top_k=0)

    def test_build_filter(self) -> None:
        assert build_filter(None) is None and build_filter([]) is None
        assert build_filter(["manual", "standard", "manual"]) == {"doc_type": {"$in": ["manual", "standard"]}}
        with pytest.raises(ValueError, match="Unknown"):
            build_filter(["blog"])

    def test_default_clients_and_healthcheck(self, loaded_index: FakeIndex, fake_embedder: FakeEmbedder) -> None:
        rag_clients.set_clients(embedder=fake_embedder, index=loaded_index)
        try:
            hits = retrieve_docs("lockout tagout procedure", min_score=0.0, namespace="ns")
            assert hits[0].source_citation == "IEC 62446-1 Sec 4.3"
            health = rag_clients.pinecone_healthcheck()
            assert health["ok"] and health["total_vector_count"] == loaded_index.count("ns")
        finally:
            rag_clients.reset_clients()

    def test_healthcheck_reports_failure(self) -> None:
        class Down:
            def describe_index_stats(self) -> None:
                raise ConnectionError("unreachable")

        rag_clients.set_clients(index=Down())
        try:
            health = rag_clients.pinecone_healthcheck()
            assert health == {"ok": False, "error": "ConnectionError: unreachable"}
        finally:
            rag_clients.reset_clients()

    def test_openrouter_embedder_config(self) -> None:
        """Non-OpenAI endpoint: no `dimensions` param sent, no tiktoken pre-tokenisation."""
        s = Settings(
            _env_file=None, openai_api_key="test-key", openai_base_url="https://openrouter.ai/api/v1",  # type: ignore[call-arg]
            embedding_model="nvidia/nemotron-3.5-embed-1b:free", embedding_dimension=None,
        )
        emb = rag_clients.build_embedder(s)
        assert emb.model == "nvidia/nemotron-3.5-embed-1b:free"
        assert emb.dimensions is None and emb.check_embedding_ctx_length is False
        assert emb.openai_api_base == "https://openrouter.ai/api/v1"

    def test_missing_keys_raise_clear_error(self) -> None:
        s = Settings(_env_file=None, openai_api_key=None, pinecone_api_key=None)  # type: ignore[call-arg]
        with pytest.raises(rag_clients.MissingCredentialsError, match="OPENAI_API_KEY"):
            rag_clients.build_embedder(s)
        with pytest.raises(rag_clients.MissingCredentialsError, match="PINECONE_API_KEY"):
            rag_clients.build_pinecone_client(s)
