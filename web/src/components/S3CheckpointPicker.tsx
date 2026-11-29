import {useEffect, useRef, useState} from 'react';
import {ApiError, getTrack2Buckets, listPtS3, type PtS3Listing} from '../lib/api';
import {Track2S3FolderBrowser} from './Track2S3FolderBrowser';

export function S3CheckpointPicker({uri,onChange}:{uri:string;onChange:(uri:string)=>void}) {
  const initial = /^s3:\/\/([^/]+)\/(.*)$/.exec(uri);
  const [bucket,setBucket] = useState(initial?.[1] ?? '');
  const [prefix,setPrefix] = useState(initial?.[2].split('/').slice(0,-1).join('/') ?? '');
  const [buckets,setBuckets] = useState<string[]>([]);
  const [homeBucket,setHomeBucket] = useState('');
  const [bucketError,setBucketError] = useState('');
  const [listing,setListing] = useState<PtS3Listing|null>(null);
  const [listedAt,setListedAt] = useState('');
  const [busy,setBusy] = useState(false);
  const [error,setError] = useState('');
  const [reload,setReload] = useState(0);
  const request = useRef(0);
  const location = `${bucket}/${prefix}`;
  useEffect(()=>{
    let alive=true;setBucketError('');
    void getTrack2Buckets().then(r=>{
      if(!alive)return;
      setBuckets(r.buckets.filter(b=>b.readable).map(b=>b.name));
      setHomeBucket(r.default);setBucket(current=>current||r.default);
    }).catch(()=>{if(alive)setBucketError('Could not read the bucket list. Refresh to retry.');});
    return()=>{alive=false;};
  },[reload]);
  // Restore saved selections, including when a different saved page is loaded.
  useEffect(()=>{
    const selected=/^s3:\/\/([^/]+)\/(.*)$/.exec(uri);
    if(selected){setBucket(selected[1]);setPrefix(selected[2].split('/').slice(0,-1).join('/'));}
  },[uri]);
  useEffect(()=>{
    const current=++request.current;
    setListing(null);setError('');setBusy(!!bucket);
    if(bucket)void listPtS3(bucket,prefix?prefix+'/':'').then(result=>{
      if(current===request.current){setListing(result);setListedAt(location);}
    }).catch(e=>{if(current===request.current)setError(e instanceof ApiError?e.detail:'Could not read this S3 folder.');})
      .finally(()=>{if(current===request.current)setBusy(false);});
    return()=>{request.current++;};
  },[bucket,prefix,reload]);
  async function more(){
    const current=++request.current;setBusy(true);setError('');
    try{
      const result=await listPtS3(bucket,prefix?prefix+'/':'',listing?.next_token);
      if(current===request.current)setListing(old=>old?{
        folders:[...new Set([...old.folders,...result.folders])],
        files:[...new Map([...old.files,...result.files].map(file=>[file.key,file])).values()],next_token:result.next_token}:result);
    }catch(e){if(current===request.current)setError(e instanceof ApiError?e.detail:'Could not read more results.');}
    finally{if(current===request.current)setBusy(false);}
  }
  const currentListing=listedAt===location?listing:null;
  const path=prefix?prefix+'/':'';
  return <div className="space-y-3">
    <label className="flex flex-wrap items-center gap-2 text-xs text-ink-secondary">Bucket
      <select aria-label="Checkpoint S3 bucket" className="tabular rounded border border-black/15 bg-page px-1.5 py-0.5 text-xs text-ink" value={bucket} onChange={e=>{setBucket(e.target.value);setPrefix('');onChange('');}}>
        {!bucket&&<option value="">Choose a bucket</option>}
        {bucket&&!buckets.includes(bucket)&&<option value={bucket}>{bucket}{bucket===homeBucket?' (home)':''}</option>}
        {buckets.map(name=><option key={name} value={name}>{name}{name===homeBucket?' (home)':''}</option>)}
      </select>
      <button type="button" className="underline" disabled={busy} onClick={()=>setReload(n=>n+1)}>Refresh</button>
    </label>
    {bucketError&&<p role="alert" className="text-critical">{bucketError}</p>}
    {bucket&&<div inert={busy||undefined}>
      <Track2S3FolderBrowser key={bucket} prefix={prefix}
        folders={(currentListing?.folders??[]).map(folder=>folder.slice(path.length).replace(/\/$/,''))}
        files={(currentListing?.files??[]).map(file=>file.key.slice(path.length))}
        onNavigate={next=>{setPrefix(next);onChange('');}}
        onSelectFile={key=>onChange(key?`s3://${bucket}/${key}`:'')}
        selectedFile={uri.startsWith(`s3://${bucket}/`)?uri.slice(bucket.length+6):''}/>
    </div>}
    {busy&&<p role="status" className="text-xs">Reading S3 folders and checkpoints...</p>}
    {currentListing?.next_token&&<button type="button" className="text-xs underline" disabled={busy} onClick={()=>void more()}>Load more results</button>}
    {uri&&<p className="tabular break-all text-xs text-ink-secondary">Selected checkpoint: {uri}</p>}
    <p className="text-xs text-ink-muted">Choose a .pt checkpoint up to 512 MB.</p>
    {error&&<p role="alert" className="text-critical">{error}</p>}
  </div>;
}
