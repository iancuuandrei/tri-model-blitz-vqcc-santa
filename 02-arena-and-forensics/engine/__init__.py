"""Core evolutionary arena engine: Archive, MAP-Elites, Bradley-Terry Elo, UCB1 Bandit, Prompt Sampler."""

from .archive import (
    ArenaSpec,
    BanditEvent,
    CandidateRecord,
    EvolutionaryArchive,
    GenerationSnapshot,
    MatchRecord,
    utc_now_iso,
)
from .elo_bandit import (
    BanditArmStats,
    BradleyTerryResult,
    EloEntry,
    HeadToHeadCell,
    UCB1Bandit,
    compute_bradley_terry_elo,
    compute_head_to_head_matrix,
)
from .map_elites import (
    DEFAULT_ARENA_GRIDS,
    AxisSpec,
    MAPElitesGrid,
    NoveltyFilter,
    build_grid_for_arena,
)
from .prompt_sampler import (
    LiteratureCard,
    PromptSampler,
    SampledBrief,
)

__all__ = [
    "ArenaSpec",
    "AxisSpec",
    "BanditArmStats",
    "BanditEvent",
    "BradleyTerryResult",
    "CandidateRecord",
    "DEFAULT_ARENA_GRIDS",
    "EloEntry",
    "EvolutionaryArchive",
    "GenerationSnapshot",
    "HeadToHeadCell",
    "LiteratureCard",
    "MAPElitesGrid",
    "MatchRecord",
    "NoveltyFilter",
    "PromptSampler",
    "SampledBrief",
    "UCB1Bandit",
    "build_grid_for_arena",
    "compute_bradley_terry_elo",
    "compute_head_to_head_matrix",
    "utc_now_iso",
]
