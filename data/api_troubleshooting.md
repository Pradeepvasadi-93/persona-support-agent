# API Troubleshooting Guide

## Authentication Errors

### 401 Unauthorized
A 401 error means the API key or bearer token supplied in your request is invalid, expired, or missing.

**Common Causes:**
- The `Authorization` header is malformed. The correct format is: `Authorization: Bearer <YOUR_API_KEY>`
- The API key has been regenerated in the dashboard, making the old key invalid.
- The key does not have the required scope (e.g., `read:data` vs `write:data`).

**Resolution Steps:**
1. Navigate to the **Developer Dashboard → API Keys** section.
2. Verify that the key shown matches the one embedded in your application config.
3. If you suspect the key has been rotated, click **Regenerate** and update all services using the old key.
4. Re-send your request with the updated `Authorization: Bearer <NEW_KEY>` header.

### 403 Forbidden
Your key is valid but your account plan does not permit this operation.

- Check your plan limits on the **Billing → Plan Details** page.
- Contact sales if you need elevated permissions or a higher tier.

---

## Rate Limiting (429 Too Many Requests)

Our API enforces the following default rate limits per API key:

| Plan       | Requests / Minute | Requests / Day |
|------------|-------------------|----------------|
| Free       | 60                | 1 000          |
| Pro        | 600               | 50 000         |
| Enterprise | Custom            | Unlimited      |

**Headers returned on a 429:**
```
X-RateLimit-Limit: 60
X-RateLimit-Remaining: 0
X-RateLimit-Reset: 1700000000   # Unix timestamp when the limit resets
Retry-After: 30                 # Seconds to wait before retrying
```

**Resolution:** Implement exponential back-off in your client. Wait `Retry-After` seconds, then retry with jitter.

---

## Database Integration Errors

### Connection Timeout
- Ensure the host, port, and TLS settings in your connection string are correct.
- Whitelist the IP range `203.0.113.0/24` on your database firewall.
- Increase the `connect_timeout` parameter in your client config to at least `10` seconds.

### Internal Server Errors (500)
- Capture the `X-Request-ID` response header and include it when contacting support.
- Retry with exponential back-off; transient 500s usually resolve within 60 seconds.
- If the error persists beyond 5 minutes, check our **Status Page** at `status.example.com`.

---

## Webhook Configuration

To receive real-time event notifications, configure a webhook endpoint:

1. Go to **Settings → Webhooks → Add Endpoint**.
2. Enter a publicly reachable HTTPS URL (e.g., `https://yourapp.com/webhooks/events`).
3. Select the event types you want to subscribe to (e.g., `payment.success`, `user.created`).
4. Copy the **Signing Secret** shown after saving.
5. Verify each incoming request by computing `HMAC-SHA256(payload, signing_secret)` and comparing it with the `X-Signature-256` header.
