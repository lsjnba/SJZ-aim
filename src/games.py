"""游戏目录：模型、录像和待适配状态共享稳定 ID，禁止跨游戏隐式回退。"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import yaml

from .runtime import data_root
ROOT = data_root()

@dataclass(frozen=True)
class Game:
    id: str
    name: str
    status: str
    model_dir: str
    replay_dir: str

def load_games(path: str | Path | None = None) -> list[Game]:
    path = Path(path) if path else ROOT / 'configs/games.yaml'
    doc = yaml.safe_load(path.read_text(encoding='utf-8'))
    return [Game(**row) for row in doc['games']]

def get_game(game_id: str) -> Game:
    for game in load_games():
        if game.id == game_id:
            return game
    raise ValueError(f'未知游戏分类：{game_id}')
