import {useEffect, useState} from 'react';
import {API_BASE_URL, beginExportDownload, getExportDownloadProgress, cancelExportDownload, type ExportDownloadProgress} from '../lib/api';
import {ExportWorkBar, archiveSize} from './Track2ExportProgress';

export function ExportDownloadButton({exportId, incomplete=false}:{exportId:string; incomplete?:boolean}) {
  const [ticket,setTicket] = useState('');
  const [progress,setProgress] = useState<ExportDownloadProgress|null>(null);
  const [error,setError] = useState('');
  const [starting,setStarting] = useState(false);
  const active = progress?.state === 'pending' || progress?.state === 'downloading';
  useEffect(() => {
    if (!ticket || !active) return;
    let alive = true;
    async function poll() {
      try { const p = await getExportDownloadProgress(ticket); if (alive) {setProgress(p); setError('');} }
      catch(e) { if (alive) setError(e instanceof Error ? e.message : 'Could not read download progress.'); }
    }
    void poll(); const timer = setInterval(poll,1000);
    return () => {alive=false;clearInterval(timer);};
  },[ticket,active]);
  async function start() {
    setStarting(true);setError('');
    try {
      const result = await beginExportDownload(exportId);
      setTicket(result.ticket);
      setProgress({state:'pending', total:result.total, transferred:0,error:''});
      const link=document.createElement('a');
      link.href=`${API_BASE_URL}/track2/catalog/transfers/${encodeURIComponent(result.ticket)}/file`;
      link.referrerPolicy='no-referrer';document.body.appendChild(link);link.click();link.remove();
    } catch(e) {setError(e instanceof Error ? e.message : 'Could not start download.');}
    finally {setStarting(false);}
  }
  return <div className="space-y-2 text-xs">
    <button className="rounded border px-3 py-2 disabled:opacity-50" disabled={starting || active} onClick={() => void start()}>{starting ? 'Preparing download…' : `Download ${incomplete ? 'incomplete ' : ''}ZIP`}</button>
    {active && <><ExportWorkBar label="Downloading ZIP to your browser" percent={progress.total ? Math.min(99,Math.floor(100*progress.transferred/progress.total)) : undefined}/>
      <p>{archiveSize(progress.transferred)} / {archiveSize(progress.total)} transferred</p>
      <button className="underline" onClick={() => void cancelExportDownload(ticket).then(()=>setProgress({...progress,state:'cancelled'})).catch(e=>setError(String(e)))}>Cancel download</button></>}
    {progress?.state === 'transferred' && <><ExportWorkBar label="ZIP transferred to browser" percent={100}/><p>{archiveSize(progress.total)} transferred. Check your browser’s downloads for final save status.</p></>}
    {progress?.state === 'cancelled' && <p>Download cancelled. You can download the ZIP again.</p>}
    {(error || progress?.error) && <p role="alert">{error || progress?.error}</p>}
  </div>;
}
