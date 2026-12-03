"""Bounded, provider-backed JagX specialist agents."""
from .base import AgentRequest, AgentResult, SpecialistAgent
from .registry import AgentRegistry
from .research import ResearchAgent
from .coding import CodingAgent
from .education import EducationAgent

__all__ = ["AgentRequest", "AgentResult", "SpecialistAgent", "AgentRegistry", "ResearchAgent", "CodingAgent", "EducationAgent"]
