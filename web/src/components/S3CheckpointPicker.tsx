import {useEffect, useRef, useState} from 'react';
import {ApiError, getTrack2Buckets, listPtS3, type PtS3Listing} from '../lib/api';

export function S3CheckpointPicker({uri,onChange}:{uri:string;onChange:(uri:string)=>void}) {
  const initial = /^s3:\/\/([^/]+)\/(.*)$/.exec(uri);
  const [bucket,setBucket] = useState(initial?.[1] ?? '');
  const [prefix,setPrefix] = useState(initial?.[2].split('/').slice(0,-1).join('/') ?? '');
  const [buckets,setBuckets] = useState<string[]>([]);
  const [listing,setListing] = useState<PtS3Listing|null>(null);
  const [busy,setBusy] = useState(false);
  const [error,setError] = useState('');
  const request = useRef(0);
  useEffect(()=>{
    let alive=true;
    void getTrack2Buckets().then(r=>{if(alive)setBuckets(r.buckets.map(b=>b.name));}).catch(()=>{});
    return()=>{alive=false;request.current++;};
  },[]);
  function reset(){request.current++;setListing(null);setError('');setBusy(false);}
  async function browse(folder=prefix,more=false){
    const current=++request.current;
    const path=folder ? folder.replace(/\/+$/,'')+'/' : '';
    setPrefix(path);setBusy(true);setError('');
    if(!more)setListing(null);
    try {
      const result=await listPtS3(bucket.trim(),path,more?listing?.next_token:'');
      if(current===request.current)setListing(old=>more&&old?{
        folders:[...new Set([...old.folders,...result.folders])],
        files:[...new Map([...old.files,...result.files].map(file=>[file.key,file])).values()],next_token:result.next_token}:result);
    }catch(e){if(current===request.current)setError(e instanceof ApiError?e.detail:'Could not list this S3 folder.');}
    finally{if(current===request.current)setBusy(false);}
  }
  return <div className="space-y-3">
    <label className="block">S3 checkpoint path (.pt, up to 512 MB)
      <input aria-label="S3 checkpoint path" className="mt-1 block w-full rounded border border-hairline bg-page p-2" value={uri} placeholder="s3://bucket/folder/model.pt" onChange={e=>onChange(e.target.value)}/>
    </label>
    <details className="rounded border border-hairline p-3" open>
      <summary className="cursor-pointer font-medium">Browse S3 checkpoints</summary>
      <div className="mt-3 flex flex-wrap items-end gap-3">
        <label>Bucket<input aria-label="Checkpoint S3 bucket" list="checkpoint-s3-buckets" className="mt-1 block rounded border border-hairline bg-page p-2" value={bucket} disabled={busy} onChange={e=>{reset();setBucket(e.target.value);}}/></label>
        <datalist id="checkpoint-s3-buckets">{buckets.map(name=><option key={name} value={name}/>)}</datalist>
        <label className="min-w-0 flex-1">Folder<input aria-label="Checkpoint S3 folder" className="mt-1 block w-full rounded border border-hairline bg-page p-2" value={prefix} disabled={busy} placeholder="Optional folder prefix" onChange={e=>{reset();setPrefix(e.target.value);}}/></label>
        <button type="button" className="rounded border px-3 py-2 disabled:opacity-40" disabled={busy||!bucket.trim()} onClick={()=>void browse()}>{busy?'Reading S3…':'Browse'}</button>
      </div>
      {prefix&&<button type="button" className="mt-2 underline" disabled={busy} onClick={()=>void browse(prefix.replace(/\/$/,'').split('/').slice(0,-1).join('/'))}>Up one folder</button>}
      {listing&&<div className="mt-3 space-y-2">
        <div className="flex flex-wrap gap-2">{listing.folders.map(folder=><button type="button" key={folder} disabled={busy} className="rounded border px-3 py-1" onClick={()=>void browse(folder)}>Folder: {folder.slice(prefix.length)}</button>)}</div>
        <label className="block">Checkpoint files<select aria-label="S3 checkpoint files" className="mt-1 block w-full rounded border border-hairline bg-page p-2" disabled={busy||!listing.files.length} value={listing.files.some(f=>f.uri===uri)?uri:''} onChange={e=>onChange(e.target.value)}>
          <option value="">Choose a .pt file</option>{listing.files.map(file=><option key={file.key} value={file.uri}>{file.key.slice(prefix.length)} · {(file.size_bytes/1024/1024).toFixed(2)} MB</option>)}
        </select></label>
        {!listing.files.length&&<p className="text-xs">No .pt files listed here. Open a folder{listing.next_token?' or load more results':''}.</p>}
        {listing.next_token&&<button type="button" className="underline" disabled={busy} onClick={()=>void browse(prefix,true)}>Load more results</button>}
      </div>}
      {error&&<p role="alert" className="mt-2 text-critical">{error}</p>}
    </details>
  </div>;
}
