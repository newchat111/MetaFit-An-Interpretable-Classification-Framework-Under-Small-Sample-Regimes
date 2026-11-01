"""Register local UCI CSVs and their OpenML XML descriptions."""

from pathlib import Path
from xml.etree import ElementTree as ET


class UCIRegistry:
    """Read a root containing datasets/ and datasets_meta/ directories."""

    def __init__(self, data_path):
        self.data_path = Path(data_path).resolve()
        self.process_metadata()

    def process_metadata(self):
        """Build experiment metadata without loading or splitting the tables."""
        registry = {}
        namespace = {"oml": "http://openml.org/openml"}
        for csv_path in sorted(self.data_path.glob("datasets/*/*.csv")):
            dataset_id = csv_path.parent.name
            metadata_path = self.data_path / "datasets_meta" / dataset_id / "description.xml"
            metadata = ET.parse(metadata_path).getroot()
            description = metadata.findtext("oml:description", namespaces=namespace).strip()
            registry[dataset_id] = {
                "csv_path": str(csv_path),
                "task": "classification",
                "role_description": "You are a senior statistician",
                "context_description": description,
                "output_col": "target",
            }
        self.registry = registry

    def get_registry(self):
        """Return dataset-ID-to-metadata entries for the experiment runner."""
        return self.registry
