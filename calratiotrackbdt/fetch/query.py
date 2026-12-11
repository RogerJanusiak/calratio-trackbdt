import logging
import uproot
import numpy as np
import awkward as ak

from pathlib import Path
from typing import Optional
from dataclasses import dataclass

from servicex import ProgressBarFormat, ServiceXSpec, Sample, deliver
from servicex import dataset as sx_dataset
from func_adl_servicex_xaodr25 import FuncADLQueryPHYS

from func_adl_servicex_xaodr25 import FADLStream
from func_adl_servicex_xaodr25.xAOD.eventinfo_v1 import EventInfo_v1
from func_adl_servicex_xaodr25.xAOD.trackparticle_v1 import TrackParticle_v1
from func_adl_servicex_xaodr25.xAOD.vertex_v1 import Vertex_v1

import ast
from func_adl import ObjectStream, func_adl_callable
from typing import Tuple, TypeVar

from ..paths import FETCH_OUTPUT

T = TypeVar("T")


logger = logging.getLogger(__name__)
sample_name = "TriggerTrackTrainingDataSample"


@dataclass
class RunConfig:
    ignore_cache: bool = False
    output: str = str(FETCH_OUTPUT)
    count: Optional[int] = None
    num_files: Optional[int] = None


@dataclass
class TopLevelEvent:
    event_info: EventInfo_v1
    tracks: FADLStream[TrackParticle_v1]
    primary_vertices: FADLStream[Vertex_v1]


def download_raw_data(dataset: str, run_config: RunConfig):
    """
    Uses a ServiceX Query to download the raw data used for training.
    This function contains all ServiceX specific code.

    Args:
        dataset (str): The name of the dataset to fetch.
        run_config (RunConfig): Run configuration, including optional num_files limit.

    Returns:
        The raw data downloaded from ServiceX formatted as a list of the files.

    """

    def _add_label_tool(s: ObjectStream[T]) -> ObjectStream[T]:
        "Add code block for a label tool initialization"
        return s.MetaData(
            {
                "metadata_type": "inject_code",
                "name": "trigger_label_tool_hlt",
                "header_includes": [
                    "InDetTrackSystematicsTools/IInDetTrackTruthFilterTool.h",
                    "InDetTrackSystematicsTools/IInDetTrackTruthOriginTool.h",
                    "AsgTools/AnaToolHandle.h",
                    "AthContainers/ConstAccessor.h",
                ],
                "private_members": [
                    "asg::AnaToolHandle<InDet::IInDetTrackTruthOriginTool> m_trackOriginTool;",
                ],
                "instance_initialization": [
                    'm_trackOriginTool("InDet::InDetTrackTruthOriginTool/InDetTrackTruthOriginTool")',
                ],
                "initialize_lines": [
                    "ANA_CHECK (m_trackOriginTool.initialize());",
                ],
                "link_libraries": [
                    "InDetTrackSystematicsToolsLib",
                    "PATInterfaces",
                    "xAODTracking",
                    "AthContainers",
                ],
            }
        )


    def _get_track_origin_callable(
        s: ObjectStream[T], a: ast.Call
    ) -> Tuple[ObjectStream[T], ast.Call]:
        new_s = s.MetaData(
            {
                "metadata_type": "add_cpp_function",
                "name": "get_track_origin",
                "code": [
                    "int origin = -100;\n",
                    "if (m_trackOriginTool->getTruth(track) != nullptr) {\n",
                    "  origin = m_trackOriginTool->getTrackOrigin(track);\n",
                    "} else {\n",
                    "  const static SG::ConstAccessor<int> acc_ftagTruthOrigin(\"ftagTruthOriginLabel\");\n",
                    "  if (acc_ftagTruthOrigin.isAvailable(*track)) {\n",
                    "    int exclusive_origin = acc_ftagTruthOrigin(*track);\n",
                    "    switch (exclusive_origin) {\n",
                    "      case 0: origin = (0x1 << 1); break;   // Pileup\n",
                    "      case 1: origin = (0x1 << 0); break;   // Fake\n",
                    "      case 2: origin = 0; break;            // Primary\n",
                    "      case 3: origin = (0x1 << 11); break;  // FromB\n",
                    "      case 4: origin = (0x1 << 11) | (0x1 << 12); break; // FromBC\n",
                    "      case 5: origin = (0x1 << 12); break;  // FromC\n",
                    "      case 6: origin = (0x1 << 6); break;   // FromTau\n",
                    "      case 7: origin = (0x1 << 3) | (0x1 << 5) | (0x1 << 7) | (0x1 << 8) | (0x1 << 9) | (0x1 << 10); break; // OtherSecondary\n",
                    "      default: origin = -400 - exclusive_origin; break; // unexpected exclusive_origin value; recoverable\n",
                    "    }\n",
                    "  } else {\n",
                    "    origin = -500;  // getTruth is null AND ftagTruthOriginLabel decoration unavailable\n",
                    "  }\n",
                    "}\n",
                ],
                "include_files": [],
                "arguments": ["track"],
                "result_name": "origin",
                "return_type": "int",
            }
        )
        return _add_label_tool(new_s), a


    @func_adl_callable(_get_track_origin_callable)
    def get_track_origin(trk: TrackParticle_v1) -> int: ...

    query = FuncADLQueryPHYS()
    query_preselection = (query
        .Select(
            lambda e: TopLevelEvent(
                event_info = e.EventInfo("EventInfo"),
                tracks = (
                    e.TrackParticles('InDetTrackParticles', calibrate=False)
                ),
                primary_vertices = (
                    e.Vertices('PrimaryVertices')
                ),
            )
        )
    )

    track_training_query = query_preselection.Where(
        lambda e: e.primary_vertices.Where(lambda v: v.vertexType() == 1).Count() > 0
    ).Select(
        lambda e: {
            'mcEventWeight': [e.event_info.mcEventWeight(0) for t in e.tracks],

            'pv_z': [e.primary_vertices.Where(lambda v: v.vertexType() == 1).First().z() for t in e.tracks],

            'pt': [t.pt() / 1000.0 for t in e.tracks],
            'eta': [t.eta() for t in e.tracks],
            'phi': [t.phi() for t in e.tracks],
            'd0': [t.d0() for t in e.tracks],
            'z0': [t.z0() for t in e.tracks],
            'theta': [t.theta() for t in e.tracks],
            'qOverP': [t.qOverP() for t in e.tracks],
            'track_vz': [t.vz() for t in e.tracks],
            "origin": [get_track_origin(t) for t in e.tracks],
        }
    )

    rucio_dataset = sx_dataset.Rucio(dataset, num_files=run_config.num_files)

    spec = ServiceXSpec(
        Sample=[
            Sample(
                Name=sample_name,
                Dataset=rucio_dataset,
                Query=track_training_query
            ),
        ]
    )

    return deliver(spec, ignore_local_cache=run_config.ignore_cache, return_exceptions=False,
                   progress_bar=ProgressBarFormat.none)


def fetch_raw_data(dataset: str, run_config: RunConfig):
    downloaded_data = download_raw_data(dataset, run_config)

    files = downloaded_data[sample_name] if downloaded_data is not None else []
    if not files:
        raise ValueError(
            "ServiceX returned zero files for this dataset. Check the DID and its "
            "available replicas on the selected ServiceX endpoint."
        )

    entries = 0
    for file in files:
        with uproot.open(file) as root_file:
            for chunk in root_file["atlas_xaod_tree"].iterate(step_size="64 MB"):
                entries += len(chunk)
                yield chunk

    logger.info(f"Received {entries} entries.")


def transform_to_training(chunk):
    chunk["delta_z0"] = chunk["z0"] + chunk["track_vz"] - chunk["pv_z"]
    chunk["pv_distance"] = np.abs(chunk["delta_z0"] * np.sin(chunk["theta"]))

    track_fields = ["pt", "phi", "eta", "d0", "qOverP", "theta", "z0",
                    "mcEventWeight", "origin", "delta_z0", "pv_distance"]
    flat = {field: ak.flatten(chunk[field]) for field in track_fields}
    valid = flat["origin"] >= 0
    flat = {name: values[valid] for name, values in flat.items()}
    flat["pileup"] = ak.where((flat['origin'] & 2) != 0, 1, 0)
    return ak.Array(flat)


def run_fetch(dataset: str, run_config: RunConfig):
    output = Path(run_config.output)
    if output.suffix != ".parquet":
        raise ValueError("Output filename must end in .parquet")
    output.parent.mkdir(parents=True, exist_ok=True)
    batches = []
    size = tracks = files = 0

    def flush():
        path = output.with_name(f"{output.stem}_{files:03d}.parquet")
        ak.to_parquet(ak.concatenate(batches), path, compression="ZSTD", compression_level=-7)
        logger.info("Wrote %s", path)
        batches.clear()

    for chunk in fetch_raw_data(dataset, run_config):
        batch = transform_to_training(chunk)
        if run_config.count is not None:
            batch = batch[:run_config.count - tracks]
        if len(batch):
            batches.append(batch)
            size += batch.nbytes
            tracks += len(batch)
        if size >= 4 * 1024**3:
            flush()
            files += 1
            size = 0
        if tracks == run_config.count:
            break
    if batches:
        flush()
        files += 1
    if tracks == 0:
        raise ValueError("No truth-labeled tracks were returned")
    logger.info("Total tracks written: %d", tracks)
