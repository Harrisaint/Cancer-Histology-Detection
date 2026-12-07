import { useEffect, useState } from 'react';
import { Box, Typography } from '@mui/material';

export default function Monitoring({ apiUrl, refreshKey }) {
  const [data, setData] = useState(null);
  useEffect(() => {
    const controller = new AbortController();
    let active = true;
    setData(null);
    Promise.all(['/health', '/stats'].map(path => fetch(`${apiUrl}${path}`, { signal: controller.signal }).then(async r => {
      if (!r.ok && r.status !== 503) throw new Error('Monitoring unavailable');
      return r.json();
    }))).then(([health, stats]) => active && setData({ health, stats })).catch(() => {});
    return () => { active = false; controller.abort(); };
  }, [apiUrl, refreshKey]);
  return <Box component="section" aria-label="Inference monitoring" sx={{ p: 3, textAlign: 'center' }}>
    <Typography variant="h6">Inference monitoring</Typography>
    {data ? <Typography variant="body2">
      Model: {data.health.status} · Logged predictions: {data.stats.total_requests} · Mean model latency: {data.stats.average_inference_ms ?? '—'} ms · Outlier flags: {data.stats.outliers_flagged}
    </Typography> : <Typography variant="body2">Monitoring unavailable</Typography>}
    <Typography variant="caption">SQLite aggregates since database creation; latency excludes upload and preprocessing. No accuracy or patient outcomes are measured.</Typography>
  </Box>;
}
