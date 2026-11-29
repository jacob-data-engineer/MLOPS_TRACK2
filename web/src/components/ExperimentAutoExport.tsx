import {useEffect,useState} from 'react';
import {ApiError,getExperimentAutoExport,saveExperimentAutoExport,getTrack2ExportDefaults,getTrack2Buckets,listTrack2Folders,
  type ExperimentAutoExportPlan,type ModelPackageOptions} from '../lib/api';
import {Track2S3FolderBrowser} from './Track2S3FolderBrowser';
import {METADATA_CATEGORIES} from './Track2CatalogMetadata';
import {ExportWorkBar} from './Track2ExportProgress';

const defaults:ModelPackageOptions={include_model:true,include_images:true,include_metadata:true,
  metadata_groups:Object.keys(METADATA_CATEGORIES),format:'zip',compression:'none'};
export function ExperimentAutoExport(){
  const [plan,setPlan]=useState<ExperimentAutoExportPlan>({enabled:false,include_variants:true,include_baseline:true,package_options:defaults});
  const [saved,setSaved]=useState<ExperimentAutoExportPlan|null>(null);
  const [error,setError]=useState(''),[busy,setBusy]=useState(false),[notice,setNotice]=useState('');
  const [buckets,setBuckets]=useState<string[]>([]),[folders,setFolders]=useState<string[]>([]),[folderError,setFolderError]=useState('');
  useEffect(()=>{let alive=true;
    void Promise.all([getExperimentAutoExport(),getTrack2ExportDefaults(),getTrack2Buckets()]).then(([value,destination,available])=>{
      if(!alive)return;
      setSaved(value);setPlan({include_variants:true,include_baseline:true,package_options:defaults,
        bucket:destination.bucket,prefix:destination.prefix,...value});
      setBuckets(available.buckets.filter(b=>b.readable).map(b=>b.name));
    }).catch(e=>{if(alive)setError(e instanceof ApiError?e.detail:'Could not load auto export settings.');});
    const timer=setInterval(()=>{void getExperimentAutoExport().then(value=>{if(alive)setSaved(value);}).catch(()=>{});},5000);
    return()=>{alive=false;clearInterval(timer);};
  },[]);
  useEffect(()=>{let alive=true;setFolders([]);setFolderError('');
    if(plan.bucket)void listTrack2Folders(plan.bucket,plan.prefix??'').then(value=>{if(alive)setFolders(value.folders);})
      .catch(()=>{if(alive)setFolderError('Could not browse folders. You can enter the destination folder above.');});
    return()=>{alive=false;};
  },[plan.bucket,plan.prefix]);
  const options=plan.package_options??defaults;
  const patch=(value:Partial<ExperimentAutoExportPlan>)=>{setPlan(p=>({...p,...value}));setNotice('Unsaved changes. Save export settings to apply them.');};
  const patchOptions=(value:Partial<ModelPackageOptions>)=>patch({package_options:{...options,...value}});
  async function save(enabled:boolean){setBusy(true);setError('');try{
    const result=await saveExperimentAutoExport({...plan,enabled});setSaved(result);setPlan(result);
    setNotice(enabled?'Auto export enabled. Current unfinished and future runs will be exported after completion.':'Auto export disabled. Exports already started will continue.');
  }catch(e){setError(e instanceof ApiError?e.detail:'Could not save auto export settings.');}finally{setBusy(false);}}
  const latest=saved?.last_result;
  return <section aria-label="Automatic experiment export" className="my-4 space-y-3 rounded border border-hairline p-4">
    <div className="flex flex-wrap items-center gap-4"><h3 className="font-semibold">Export experiment models</h3>
      <label className="flex items-center gap-2 text-sm"><input type="checkbox" checked={saved?.enabled??false} disabled={busy||!saved} onChange={e=>void save(e.target.checked)}/> Auto export</label>
    </div>
    <p className="text-xs">Checks completed runs in the background, even with this page closed. Exports each run once, after training and comparison finish. Enabling includes current unfinished and future runs; older completed runs are not exported.</p>
    <fieldset disabled={busy||!saved} className="space-y-3 text-xs">
      <div className="flex flex-wrap gap-4">
        <label><input type="checkbox" checked={plan.include_variants??true} onChange={e=>patch({include_variants:e.target.checked})}/> All successful variants</label>
        <label><input type="checkbox" checked={plan.include_baseline??true} onChange={e=>patch({include_baseline:e.target.checked})}/> Original baseline</label>
      </div>
      <div className="flex flex-wrap gap-4">
        <label><input type="checkbox" checked={options.include_model} onChange={e=>patchOptions({include_model:e.target.checked})}/> Model (.pt)</label>
        <label><input type="checkbox" checked={options.include_images} onChange={e=>patchOptions({include_images:e.target.checked})}/> Actual images and labels</label>
        <label><input type="checkbox" checked={options.include_metadata} onChange={e=>patchOptions({include_metadata:e.target.checked})}/> Metadata</label>
      </div>
      {options.include_metadata&&<details><summary>Metadata categories</summary><div className="grid gap-1 md:grid-cols-2">{Object.keys(METADATA_CATEGORIES).map(group=><label key={group}><input type="checkbox" checked={options.metadata_groups?.includes(group)??true} onChange={e=>patchOptions({metadata_groups:e.target.checked?[...(options.metadata_groups??Object.keys(METADATA_CATEGORIES)),group]:(options.metadata_groups??Object.keys(METADATA_CATEGORIES)).filter(g=>g!==group)})}/> {group}</label>)}</div></details>}
      <div className="grid gap-3 md:grid-cols-2">
        <label>Bucket<select aria-label="Auto export bucket" className="mt-1 block w-full rounded border bg-page p-2" value={plan.bucket??''} onChange={e=>patch({bucket:e.target.value,prefix:''})}><option value="">Choose a bucket</option>{plan.bucket&&!buckets.includes(plan.bucket)&&<option>{plan.bucket}</option>}{buckets.map(b=><option key={b}>{b}</option>)}</select></label>
        <label>Folder (new or existing)<input aria-label="Auto export folder" className="mt-1 block w-full rounded border p-2" value={plan.prefix??''} onChange={e=>patch({prefix:e.target.value.replace(/^\/+/, '')})}/></label>
      </div>
      {plan.bucket&&<Track2S3FolderBrowser key={plan.bucket} prefix={plan.prefix??''} selected={plan.prefix??''} folders={folders} onNavigate={prefix=>patch({prefix})} onSelect={prefix=>patch({prefix})} allowCreate/>}
      {folderError&&<p>{folderError}</p>}
      <label className="block">Export as <select aria-label="Auto export format" className="rounded border bg-page p-1" value={options.format} onChange={e=>patchOptions({format:e.target.value as 'zip'|'folder'})}><option value="zip">ZIP file</option><option value="folder">Files directly into a folder</option></select></label>
      {options.format==='zip'&&<label className="block">ZIP compression <select aria-label="Auto export compression" className="rounded border bg-page p-1" value={options.compression??'none'} onChange={e=>patchOptions({compression:e.target.value as ModelPackageOptions['compression']})}><option value="none">Uncompressed ZIP</option><option value="low">Low</option><option value="medium">Medium</option><option value="maximum">Maximum</option></select></label>}
      <p className="break-all">Destination: s3://{plan.bucket||'[choose bucket]'}/{plan.prefix?plan.prefix.replace(/\/+$/,'')+'/':''}run-[number]/</p>
      <p>Uses each run’s preserved dataset and exact split. Variant names and run numbers are retained. Selected models share one package and one dataset copy. Export-started and export-finished email preferences apply.</p>
      <button type="button" className="rounded border px-3 py-1" onClick={()=>void save(saved?.enabled??false)}>Save export settings</button>
    </fieldset>
    {notice&&<p role="status" className="text-xs">{notice}</p>}{error&&<p role="alert" className="text-xs text-critical">{error}</p>}
    {latest&&<div className="space-y-1 text-xs"><p>Latest auto export: Run {latest.run_number??'—'} / {latest.state}</p>
      {latest.state==='building'&&<ExportWorkBar label={latest.stage||'Building export'} percent={latest.total_files?100*(latest.processed_files??0)/latest.total_files:undefined}/>}
      {latest.destination_uri&&<p className="break-all">{latest.destination_uri}</p>}{latest.error&&<p role="alert">{latest.error}</p>}
      {['failed','partial','cancelled'].includes(latest.state)&&<p>Review this export in the Data Catalog. Use manual export to retry; the watcher does not create duplicate packages.</p>}
    </div>}
  </section>;
}
