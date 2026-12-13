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

To send a message or book a time, pass your Direct API key.

```python
toolkit = OdileDirectToolkit(api_key=direct_api_key)
```

The default toolkit exposes ten tools. Use `OdileDirectToolkit(api_key=direct_api_key, profile="direct")` to add `open_request`, `get_request`, `claim_request`, `cancel_request`, `check_reply_status` and `reach_business`. `reach_business` leaves one message in a single call: as a Direct task when the number is on Odile Direct, or by phoning a US or Canadian business line when it is not. Get the person's permission first and reuse `message_id` on a retry. Keep customer links and handoff codes private. Cancel only when the customer asks.

Both profiles accept `request_id` with the `book` skill. For a retry, keep the same data and `message_id`. If omitted, the toolkit derives the key from the business, skill, data and any request ID. Availability checks without an explicit key request fresh times. Before upgrading, check any uncertain 0.1.x booking with the original client and key. Older toolkits ignored `request_id`.

A call requires the person's permission, `on_behalf_consent=True` and a stable `message_id`. Set `purpose="message"` to leave the person's message without questions. By default, a call asks for information. Earlier toolkits ignored `purpose`.

See the [developer documentation](https://odilelabs.com/developers) and [pricing](https://odilelabs.com/pricing).
