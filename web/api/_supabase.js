// Shared helper: read-only queries against Supabase's REST API with the publishable key.
const BASE = process.env.SUPABASE_URL;
const KEY = process.env.SUPABASE_PUBLISHABLE_KEY;
const PAGE = 1000; // PostgREST returns at most 1,000 rows per request

async function fetchRange(path, from, to) {
  const res = await fetch(`${BASE}/rest/v1/${path}`, {
    headers: { apikey: KEY, Authorization: `Bearer ${KEY}`, Range: `${from}-${to}`, "Range-Unit": "items" },
  });
  if (!res.ok) throw new Error(`Supabase ${res.status}: ${await res.text()}`);
  return res.json();
}

export function query(path) {
  return fetchRange(path, 0, PAGE - 1);
}

/** Every row of a query, fetched 1,000 at a time. Use a stable order in `path`. */
export async function queryAll(path, max = 50000) {
  const rows = [];
  for (let from = 0; from < max; from += PAGE) {
    const page = await fetchRange(path, from, from + PAGE - 1);
    rows.push(...page);
    if (page.length < PAGE) break;
  }
  return rows;
}

export function send(res, handler) {
  return handler()
    .then((data) => {
      res.setHeader("Cache-Control", "s-maxage=300, stale-while-revalidate=3600");
      res.status(200).json(data);
    })
    .catch((err) => {
      console.error(err);
      res.status(502).json({ error: "upstream error" });
    });
}

export const validTicker = (t) => /^[A-Z0-9]{2,5}\.SI$/.test(t || "");
