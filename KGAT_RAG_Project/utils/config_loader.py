import yaml
import os
from typing import Dict, Any

class ConfigLoader:

    def __init__(self, config_path: str = None):
        if config_path is None:
            config_path = os.path.join(
                os.path.dirname(os.path.dirname(__file__)),
                "configs", "config.yaml"
            )
        self.config_path = config_path
        self.config = self._load_config()

    def _load_config(self) -> Dict[str, Any]:
        try:
            with open(self.config_path, 'r', encoding='utf-8') as f:
                return yaml.safe_load(f)
        except FileNotFoundError:
            print(f"配置文件未找到: {self.config_path}")
            return {}
        except yaml.YAMLError as e:
            print(f"配置文件解析错误: {e}")
            return {}

    def get(self, key: str, default=None) -> Any:
        keys = key.split('.')
        value = self.config

        try:
            for k in keys:
                value = value[k]
            return value
        except (KeyError, TypeError):
            return default

    def update(self, key: str, value: Any):
        keys = key.split('.')
        config = self.config

        for k in keys[:-1]:
            if k not in config:
                config[k] = {}
            config = config[k]

        config[keys[-1]] = value

    def save(self, path: str = None):
        if path is None:
            path = self.config_path

        with open(path, 'w', encoding='utf-8') as f:
            yaml.dump(self.config, f, default_flow_style=False, allow_unicode=True)

    def __getitem__(self, key: str) -> Any:
        return self.get(key)

    def __repr__(self) -> str:
        return yaml.dump(self.config, default_flow_style=False, allow_unicode=True)


if __name__ == "__main__":
    config = ConfigLoader()
    print(config)
    print("Milvus URI:", config.get("vector_db.milvus.uri"))
    print("嵌入模型:", config.get("embedding.model_name"))
