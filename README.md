# langchain-odile

LangChain tools for finding a business by phone and sending requests through Odile Direct.

```sh
pip install langchain-odile
```

```python
from langchain.agents import create_agent
from langchain_odile import OdileDirectToolkit

# Supply a LangChain-compatible model. A lookup needs no API key.
toolkit = OdileDirectToolkit()
tools = toolkit.get_tools()
agent = create_agent(model=model, tools=tools)
result = agent.invoke({
    "messages": [{"role": "user", "content": "Find +15615295370"}]
})
print(result)
```

`+15615295370` is Demo Bay Club, our demo business, so this first lookup returns its Direct card.
A number that is not on Odile Direct answers `not_found` with a link the business can use to claim it.

To send a message or book a time, pass your Direct API key:

```python
toolkit = OdileDirectToolkit(api_key="YOUR_API_KEY")
```

See the [developer documentation](https://odilelabs.com/developers) and [pricing](https://odilelabs.com/pricing).
