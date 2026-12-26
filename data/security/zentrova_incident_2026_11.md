# Incident Report INC-2026-118: Payment Webhook Outage

Internal. Engineering only.

## Summary

On 12 November 2026, payment webhooks failed for 3 hours and 40 minutes after a database password was rotated without updating the webhook service. 1,214 customer payments were delayed; none were lost.

## Root cause

The rotation script updated the API servers but not the webhook workers, which kept the old database password in an environment variable.

## Follow-up actions

All service credentials move to the secrets manager by 31 January 2027 (owner: the Platform team). An alert now fires when webhook failures exceed 1% for 5 minutes.
