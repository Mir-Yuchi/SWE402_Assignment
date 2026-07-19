# n8n Workflow Setup

This workflow is the agentic layer: a webhook receives a customer record, the model
predicts churn, a Gemini-powered AI Agent reasons over the result and drafts a retention
action, and a Telegram alert is sent for at-risk customers.

## Prerequisites

- Node.js (already installed).
- The prediction API deployed and reachable (its public `/predict` URL).
- A Google AI Studio API key: https://aistudio.google.com/apikey
- A Telegram bot token from **@BotFather** and your chat ID.

## Steps

1. **Start n8n**

   ```bash
   npx n8n
   ```

   Open http://localhost:5678 and create a local owner account.

2. **Import the workflow**

   Workflows → **Import from File** → select `n8n/churn_workflow.json`.
   (If any node shows an "update available" chip, open it once — n8n migrates it
   automatically. Nothing else to change.)

3. **Prediction URL (already set)**

   The **Call Prediction API** node is already pointed at the deployed service
   (`https://churn-prediction-api-qsac.onrender.com/predict`). Only change it if you redeploy
   under a different URL.

4. **Connect Google Gemini**

   Open **Google Gemini Chat Model** → create a credential with your Google AI Studio
   API key → pick an available model (e.g. `gemini-2.0-flash`).

5. **Connect Telegram**

   - In Telegram, message **@BotFather** → `/newbot` → copy the **bot token**.
   - Get your **chat ID**: message your new bot once, then open
     `https://api.telegram.org/bot<token>/getUpdates` and read `result[].message.chat.id`
     (or message **@userinfobot**).
   - Open **Send Telegram Alert** → add a Telegram credential with the bot token →
     set **Chat ID** to your chat ID (replace `REPLACE_WITH_YOUR_CHAT_ID`).

6. **Activate and run**

   Toggle the workflow **Active** (top-right), then trigger it:

   ```bash
   bash n8n/test_request.sh
   ```

   The webhook returns the agent's decision as JSON, and — because the sample customer
   is high-risk — a retention message arrives in your Telegram chat.

   To test without activating: click **Execute workflow**, then run the script with the
   test URL: `bash n8n/test_request.sh http://localhost:5678/webhook-test/churn`.

## Screenshots to capture for the report

1. The full canvas showing all nodes wired together.
2. A successful execution (green checkmarks on every node).
3. The retention message in your Telegram chat.

## If JSON import is unavailable on your version

Build it manually in this order and wire them left to right:
`Webhook (POST, path "churn", respond via "Respond to Webhook")` →
`Code (pass the body through)` → `HTTP Request (POST to your /predict URL)` →
`AI Agent (Define prompt; attach Google Gemini Chat Model)` →
`Code (parse the agent's JSON)` → then fan out to `Respond to Webhook` and an
`IF (risk_tier is not "low")` whose true branch is `Telegram (Send Message)`.
