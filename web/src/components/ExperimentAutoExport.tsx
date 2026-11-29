import {useEffect,useRef,useState} from 'react';
import {ApiError,getExperimentAutoExport,saveExperimentAutoExport,getTrack2ExportDefaults,
  type ExperimentAutoExportPlan,type ModelPackageOptions,type Track2ExportSettings} from '../lib/api';
import {METADATA_CATEGORIES} from './Track2CatalogMetadata';
import {ExportWorkBar} from './Track2ExportProgress';

const defaults:ModelPackageOptions={include_model:true,include_images:true,include_metadata:true,
  metadata_groups:Object.keys(METADATA_CATEGORIES),format:'zip',compression:'none'};
export function ExperimentAutoExport({settings,onChange}:{settings:Track2ExportSettings;onChange:(value:Track2ExportSettings)=>void}){
  const [saved,setSaved]=useState<ExperimentAutoExportPlan|null>(null);
  const [variants,setVariants]=useState(true),[baseline,setBaseline]=useState(true);
  const [error,setError]=useState(''),[busy,setBusy]=useState(false),[notice,setNotice]=useState('');
  const rankingKey=JSON.stringify([settings.highest_ranked_only??false,settings.ranking_metric??'mAP50-95']);
  const observedRanking=useRef(rankingKey);
  const saving=useRef(false);
  const saveRevision=useRef(0);
  useEffect(()=>{let alive=true;
    void getExperimentAutoExport().then(async value=>{
      if(!alive)return;
      setSaved(value);setVariants(value.include_variants??true);setBaseline(value.include_baseline??true);
      if(value.enabled&&value.bucket){
        observedRanking.current=JSON.stringify([value.highest_ranked_only??false,value.ranking_metric??'mAP50-95']);
        onChange({...settings,destination:'s3',bucket:value.bucket,prefix:value.prefix??'',package_options:value.package_options??defaults,highest_ranked_only:value.highest_ranked_only??false,ranking_metric:value.ranking_metric??"mAP50-95"});
      }
      else if(!settings.bucket){const destination=await getTrack2ExportDefaults();if(alive)onChange({...settings,...destination,package_options:settings.package_options??defaults});}
    }).catch(e=>{if(alive)setError(e instanceof ApiError?e.detail:'Could not load auto export settings.');});
    const timer=setInterval(()=>{const revision=saveRevision.current;if(!saving.current)void getExperimentAutoExport().then(value=>{if(alive&&!saving.current&&revision===saveRevision.current)setSaved(value);}).catch(()=>{});},5000);
    return()=>{alive=false;clearInterval(timer);};
  },[]);
  useEffect(()=>{
    if(!saved||busy)return;
    const changed=observedRanking.current!==rankingKey;
    observedRanking.current=rankingKey;
    if(changed&&saved.enabled)void save(true);
  },[rankingKey,saved?.enabled,busy]);
  async function save(enabled:boolean){
    setError('');setNotice('');
    if(enabled&&settings.destination!=='s3'){setError('Choose S3 bucket and folder below before enabling Auto export.');return;}
    saveRevision.current+=1;saving.current=true;setBusy(true);
    try{
      const result=await saveExperimentAutoExport({enabled,bucket:settings.bucket,prefix:settings.prefix,
        include_variants:settings.highest_ranked_only?true:variants,include_baseline:settings.highest_ranked_only?true:baseline,highest_ranked_only:settings.highest_ranked_only??false,ranking_metric:settings.ranking_metric??"mAP50-95",package_options:settings.package_options??defaults});
      setSaved(result);setNotice(enabled?'Auto export enabled using the export options below.':'Auto export disabled. Exports already started will continue.');
    }catch(e){setError(e instanceof ApiError?e.detail:'Could not save auto export settings.');}finally{saving.current=false;setBusy(false);}
  }
  const latest=saved?.last_result;
  return <div aria-label="Automatic experiment export" className="space-y-2">
    <div className="flex flex-wrap items-center gap-4"><h3 className="font-semibold">Export experiment models</h3>
      <label className="flex items-center gap-2 text-sm"><input type="checkbox" checked={saved?.enabled??false} disabled={busy||!saved} onChange={e=>void save(e.target.checked)}/> Auto export</label>
    </div>
    <p className="text-xs">Auto export uses the package items, S3 destination and compression selected below. It watches current unfinished and future runs, exporting each once after training and comparison finish, even with this page closed. Older completed runs are not exported automatically.</p>
    <div className="flex flex-wrap items-center gap-4 text-xs">
      <span>{settings.highest_ranked_only?"Rank candidates:":"Automatically include:"}</span>
      <label><input type="checkbox" checked={settings.highest_ranked_only||variants} disabled={busy||settings.highest_ranked_only} onChange={e=>setVariants(e.target.checked)}/> All successful variants</label>
      <label><input type="checkbox" checked={settings.highest_ranked_only||baseline} disabled={busy||settings.highest_ranked_only} onChange={e=>setBaseline(e.target.checked)}/> Original baseline</label>
      {saved?.enabled&&<button type="button" disabled={busy} className="rounded border px-3 py-1" onClick={()=>void save(true)}>Save auto export settings</button>}
    </div>
    {saved?.enabled&&saved.highest_ranked_only&&<p role="status" className="text-xs">Watching new runs automatically: after each run's comparison completes, export only its highest-ranking baseline or variant by {saved.ranking_metric??'mAP50-95'}. The experiment currently displayed does not limit this watcher.</p>}
    {saved?.enabled&&<p className="text-xs">Automatic destination: s3://{saved.bucket}/{saved.prefix?saved.prefix.replace(/\/+$/,'')+'/':''}run-[number]/. Highest-ranking and metric changes apply automatically. For other options, click Save auto export settings.</p>}
    {busy&&<p role="status" className="text-xs">Saving auto export settings...</p>}
    {notice&&<p role="status" className="text-xs">{notice}</p>}{error&&<p role="alert" className="text-xs text-critical">{error}</p>}
    {latest&&<div className="space-y-1 text-xs"><p>Latest auto export: Run {latest.run_number??'—'} / {latest.state}</p>
      {latest.state==='building'&&<ExportWorkBar label={latest.stage||'Building export'} percent={latest.total_files?100*(latest.processed_files??0)/latest.total_files:undefined}/>}
      {latest.destination_uri&&<p className="break-all">{latest.destination_uri}</p>}{latest.error&&<p role="alert">{latest.error}</p>}
    </div>}
  </div>;
}
