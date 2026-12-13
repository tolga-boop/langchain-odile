"""Toolkit for Odile Direct."""

from typing import Literal

from langchain_core.tools import BaseToolkit
from pydantic import ConfigDict, Field

from .client import OdileDirectClient
from .tools import make_tools


class OdileDirectToolkit(BaseToolkit):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    client: OdileDirectClient = Field(exclude=True)
    profile: Literal["default", "direct"] = "default"

    def __init__(self, api_key=None, base_url="https://odilelabs.com/mcp/direct", **kwargs):
        client = kwargs.pop("client", None) or OdileDirectClient(base_url=base_url, api_key=api_key)
        super().__init__(client=client, **kwargs)

    def get_tools(self):
        return make_tools(self.client, profile=self.profile)
