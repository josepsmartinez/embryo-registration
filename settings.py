import yaml
from pydantic import BaseModel

class ScaleSetting(BaseModel):
    z: float
    y: float
    x: float

    def as_zyx(self) -> tuple:
        return (self.z, self.y, self.x)

class ImageRegistrationSetting(BaseModel):
    downsample_scale: int

class ChunkSize(BaseModel):
    y: int
    x: int

class ChunkingSetting(BaseModel):
    size: ChunkSize


class ConfigModel(BaseModel):
    scale: ScaleSetting
    chunking: ChunkingSetting
    image_registration: ImageRegistrationSetting

    @classmethod
    def from_file(cls, yaml_path="settings.yaml") -> "ConfigModel":
        with open(yaml_path) as f:
            yaml_data = yaml.safe_load(f)
        return ConfigModel(**yaml_data)
