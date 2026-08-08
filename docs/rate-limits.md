# Rate Limits

The API enforces rate limits to protect service stability.

If you exceed the rate limit, the API returns HTTP 429. Retry using exponential backoff.
