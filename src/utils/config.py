import yaml
import json
from typing import Dict,Any

class Config:
    def __init__(self,config_dict:Dict[str,any]=None):
        self.config = config_dict or {}
    
    def __getattr__(self, name):
        if name in self.config:
            return self.config[name]
        raise AttributeError(f"config has no attribute name '{name}'")
    @classmethod
    def from_yaml(cls,file_path:str):
        with open(file_path, 'r') as f:
            config_dict = yaml.safe_load(f)
        return cls(config_dict)
    
    @classmethod
    def from_json(cls,file_path:str):
        with open(file_path) as f:
            config_dict = json.load(f)
        return cls(config_dict)
    
    def to_dict(self):
        return self.config 
        