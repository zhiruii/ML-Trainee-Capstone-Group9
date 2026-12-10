// Shared helper: read-only queries against Supabase's REST API with the publishable key.
const URL = process.env.SUPABASE_URL;
const KEY = process.env.SUPABASE_PUBLISHABLE_KEY;

export async function query(path) {
  const res = await fetch(`${URL}/rest/v1/${path}`, { headers: { apikey: KEY, Authorization: `Bearer ${KEY}` } });
  if (!res.ok) throw new Error(`Supabase ${res.status}: ${await res.text()}`);
  return res.json();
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
