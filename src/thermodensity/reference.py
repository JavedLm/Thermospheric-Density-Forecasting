import hashlib
import json
from pathlib import Path, PurePosixPath


PUBLIC_EXPORTS = {
    "test_metrics": "results/tables/test_metrics.csv",
    "test_counts": "results/tables/test_counts.csv",
    "paired_intervals": "results/tables/paired_intervals.csv",
    "block_counts": "results/tables/block_counts.csv",
    "block_sensitivity": "results/tables/block_length_sensitivity.csv",
    "feature_ranges": "results/tables/feature_ranges.csv",
    "density_ranges": "results/tables/density_ranges.csv",
    "orbital_shift_figure": "results/figures/orbital_shift.png",
}


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    content = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(content, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return content


def artifact_records(value):
    if isinstance(value, dict):
        if "path" in value and "sha256" in value:
            yield value
            return
        for child in value.values():
            yield from artifact_records(child)
    elif isinstance(value, list):
        for child in value:
            yield from artifact_records(child)


class ReferenceVerifier:
    def __init__(self, data_root, recorded_root):
        self.data_root = Path(data_root).expanduser().resolve()
        self.recorded_root = PurePosixPath(recorded_root)
        self.verified = {}

        if not self.data_root.is_dir():
            raise FileNotFoundError(f"Missing data root: {self.data_root}")
        if not self.recorded_root.is_absolute():
            raise ValueError("The recorded data root must be absolute.")

    def check(self, record):
        source_name = record["path"]
        expected = record["sha256"]

        if not isinstance(source_name, str) or not source_name:
            raise ValueError("Artifact path must be a nonempty string.")
        if (
            not isinstance(expected, str)
            or len(expected) != 64
            or any(character not in "0123456789abcdef" for character in expected)
        ):
            raise ValueError(f"Invalid SHA-256 for {source_name}")

        source = PurePosixPath(source_name)

        # Keep archived manifests unchanged; remap their original root.
        relative = (
            source.relative_to(self.recorded_root)
            if source.is_absolute()
            else source
        )

        if ".." in relative.parts:
            raise ValueError(f"Parent traversal is not allowed: {source_name}")

        path = self.data_root.joinpath(*relative.parts).resolve()

        if not path.is_relative_to(self.data_root):
            raise ValueError(f"Artifact resolves outside the data root: {path}")
        if not path.is_file():
            raise FileNotFoundError(f"Missing artifact: {path}")

        previous = self.verified.get(path)
        if previous is not None:
            if previous != expected:
                raise ValueError(f"Conflicting checksums for {path}")
            return path

        if sha256_file(path) != expected:
            raise ValueError(f"Checksum mismatch: {path}")

        self.verified[path] = expected
        return path


def _verified_reference(config_path, data_root):
    config = read_json(config_path)

    if config["schema_version"] != 1:
        raise ValueError("Unsupported reference configuration version.")

    verifier = ReferenceVerifier(
        data_root,
        config["recorded_data_root"],
    )

    files = config["files"]
    resolved = {
        name: verifier.check(record)
        for name, record in files.items()
    }

    protocol = read_json(resolved["protocol"])
    inventory = read_json(resolved["inventory"])
    scoring = read_json(resolved["scoring_manifest"])
    uncertainty = read_json(resolved["uncertainty_config"])

    protocol_id = hashlib.sha256(
        json.dumps(protocol, sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]

    if (
        protocol_id != config["reference_protocol_id"]
        or inventory["protocol_id"] != protocol_id
        or scoring["protocol_id"] != protocol_id
        or uncertainty["protocol_id"] != protocol_id
    ):
        raise ValueError("Reference protocol identifiers disagree.")

    if (
        inventory["protocol_sha256"] != files["protocol"]["sha256"]
        or scoring["inventory_sha256"] != files["inventory"]["sha256"]
        or uncertainty["scoring_manifest_sha256"]
        != files["scoring_manifest"]["sha256"]
        or uncertainty["settings"] != protocol["uncertainty"]
    ):
        raise ValueError("Reference manifests disagree.")

    for document in [protocol, inventory]:
        for record in artifact_records(document):
            verifier.check(record)

    forecast_sources = scoring["forecast_sources"]

    for name, source in forecast_sources.items():
        verifier.check({
            "path": source["csv_path"],
            "sha256": source["csv_sha256"],
        })

        metadata_path = verifier.check({
            "path": source["metadata_path"],
            "sha256": source["metadata_sha256"],
        })
        forecast_metadata = read_json(metadata_path)
        binding = forecast_metadata["binding"]

        if (
            binding["protocol_id"] != protocol_id
            or binding["inventory_sha256"] != files["inventory"]["sha256"]
        ):
            raise ValueError(f"Incompatible forecast metadata: {name}")

        component = name.rsplit("/", 1)[-1]
        original_directory = PurePosixPath(source["metadata_path"]).parent

        related = {}
        if component == "arf":
            related = {
                "arf_state.pkl": forecast_metadata["state_sha256"],
                "arf_trace.csv": forecast_metadata["trace_sha256"],
                "arf_update_audit.csv": forecast_metadata["update_audit_sha256"],
            }
        elif component == "nrlmsis":
            related = {
                "nrlmsis_online_state.json": forecast_metadata["state_sha256"],
                "nrlmsis_online_trace.csv": forecast_metadata["trace_sha256"],
                "nrlmsis_update_audit.csv": forecast_metadata["update_audit_sha256"],
                "nrlmsis_raw.csv": binding["raw_forecast_sha256"],
            }
        elif component not in {"tabular_static", "lstm_static"}:
            raise ValueError(f"Unknown forecast component: {component}")

        for filename, checksum in related.items():
            verifier.check({
                "path": str(original_directory / filename),
                "sha256": checksum,
            })

    summary = {
        "protocol_id": protocol_id,
        "registered_files_verified": len(verifier.verified),
        "scored_forecast_files": len(forecast_sources),
        "fitted_models": sum(
            len(models) for models in inventory["models"].values()
        ),
        "scientific_pipeline_reexecuted": False,
    }

    return config, verifier, summary


def verify_reference(config_path, data_root):
    _, _, summary = _verified_reference(config_path, data_root)
    return summary


def export_results(config_path, data_root, output_dir):
    config, verifier, summary = _verified_reference(config_path, data_root)
    output_root = Path(output_dir).expanduser().resolve()

    if (
        output_root.is_relative_to(verifier.data_root)
        or verifier.data_root.is_relative_to(output_root)
    ):
        raise ValueError("Keep the export project separate from the data root.")

    planned = {}
    exported_hashes = {}

    for key, destination in PUBLIC_EXPORTS.items():
        source = verifier.check(config["files"][key])
        target = output_root / destination

        planned[target] = source.read_bytes()
        exported_hashes[destination] = config["files"][key]["sha256"]

    provenance = {
        "reference_protocol_id": config["reference_protocol_id"],
        "reference_protocol_sha256": config["files"]["protocol"]["sha256"],
        "scoring_manifest_sha256": config["files"]["scoring_manifest"]["sha256"],
        "exported_files": exported_hashes,
        "raw_data_or_model_checkpoints_exported": False,
    }

    planned[output_root / "results" / "provenance.json"] = (
        json.dumps(provenance, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")

    # Check all destinations before writing any files.
    for target, content in planned.items():
        if target.exists():
            if not target.is_file() or target.read_bytes() != content:
                raise FileExistsError(
                    f"Refusing to overwrite different existing content: {target}"
                )

    for target, content in planned.items():
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            with target.open("xb") as handle:
                handle.write(content)

        if target.read_bytes() != content:
            raise OSError(f"Export verification failed: {target}")

    return {
        **summary,
        "output_directory": str(output_root),
        "exported_result_assets": len(PUBLIC_EXPORTS),
        "notebooks_modified": False,
    }
