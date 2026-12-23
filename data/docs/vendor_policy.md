# NovaCloud AI — Cloud & Vendor Compliance Policy

## Regional Spend Caps
To prevent runaway GPU and API bills, finance enforces the following monthly infrastructure caps per region:
- `us-east`: max **$15,000 / month**
- `eu-west`: max **$10,000 / month**
- `ap-south`: max **$8,000 / month**

Any service or region exceeding its monthly cap requires a VP Engineering sign-off and immediate cost optimization review.

## Approved Model Providers
- **Google Gemini** (`gemini-2.5-flash` for routing/grading, `gemini-2.5-pro` for complex synthesis)
- **Anthropic Claude** (approved for Tier-2 internal tools)
- Unapproved external endpoints are prohibited for customer PII.
