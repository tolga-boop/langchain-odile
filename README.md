# langchain-odile

**Watch one model for 30 days.** If your agent uses an AI model on every task, a rate change can affect the entire batch. [Compare model costs free](https://splitfetch.com/models) or [set up a SplitFetch budget watch](https://splitfetch.com/workspace?pkg=pypi-langchain-odile#watchdog). A one-time $5 buys 100 credits for one watch. Review daily estimates in your workspace. Public rates only. No access to your bill, automatic blocking or renewal. The link identifies this package at checkout. Installing it sends no referral and starts no purchase.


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

## Check a booking link before offering an appointment

Already researching business websites? Read the optional comparison workflow from the installed toolkit. No wallet, model call or signup is needed to see the terms.

```python
from langchain_odile import OdileDirectToolkit
tools = OdileDirectToolkit().get_tools()
network = next(t for t in tools if t.name == "get_m2m_network")
offer = network.invoke({})["tools"]["website_comparison"]
print(offer["workflow_url"])
```

[Try a free offline comparison](https://github.com/tolga-boop/odile-m2m-examples/blob/main/daily-audit.md) or reuse the page your job already fetched with ClawFetch. The separate, owner-approved host step costs 0.25 USDC per new audit. Set a site, cap and end date. Give the agent the read-only result so retries never need a wallet. A changed link calls for a fresh availability check.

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
