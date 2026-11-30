import {useEffect,useState} from 'react';
import {getTrack2PullControl,getTrack2Detectors,inspectPtRegistered} from '../lib/api';
import {preparationClasses} from '../lib/preparationClasses';
import {usePageSnapshot} from '../lib/pageSnapshot';
import {Card} from './Card';

export type TrainingClasses = {source:'model_name'|'dataset'|'checkpoint';classes:Record<string,string>;ready:boolean};
export function TrainingClassSource({detector,checkpoint,onChange}:{detector:string;checkpoint:string;onChange:(value:TrainingClasses)=>void}) {
  const [source,setSource]=useState<TrainingClasses['source']>('model_name');
  const [classes,setClasses]=useState<Record<string,string>>({});
  const [name,setName]=useState('');
  const [error,setError]=useState('');
  const [loading,setLoading]=useState(false);
  usePageSnapshot('training-class-source',{source},v=>setSource(v.source));
  useEffect(()=>{
    let cancelled=false;
    setLoading(true);setError('');setClasses({});
    onChange({source,classes:{},ready:false});
    async function load(){
      try {
        let result:Record<string,string>={};let label='';
        if(source==='dataset'){
          const status=await getTrack2PullControl();
          const prep=status.config.training_data_preparation;
          result=preparationClasses(prep?.config);label=prep?.name||'No Data Preparation file loaded';
        } else if(source==='checkpoint') {
          if(!checkpoint)throw new Error('Select a starting model version above.');
          const pt=await inspectPtRegistered(checkpoint);
          result=Object.fromEntries([...pt.classes].sort((a,b)=>a.id-b.id).map((row,i)=>[String(i),row.name]));label=checkpoint.split('/').slice(-2).join(' / ');
        } else {
          const response=await getTrack2Detectors();const model=response.detectors.find(d=>d.slug===detector);
          result=model?.classes||{};label=model?.label||'Select a Model Name above';
        }
        if(!cancelled){setClasses(result);setName(label);onChange({source,classes:result,ready:Object.keys(result).length>0});}
      } catch(e){if(!cancelled)setError(e instanceof Error?e.message:'Could not read classes.');}
      finally{if(!cancelled)setLoading(false);}
    }
    void load();return()=>{cancelled=true;};
  },[source,detector,checkpoint,onChange]);
  return <Card title="Training class source" collapsible={false}>
    <div className="flex flex-wrap gap-4 text-sm">
      {([['dataset','Data Preparation file — all dataset classes'],['checkpoint','Selected model .pt file'],['model_name','Selected Model Name — saved target classes']] as const).map(([value,label])=><label key={value} className="flex items-center gap-2"><input type="radio" name="training-class-source" checked={source===value} onChange={()=>setSource(value)}/>{label}</label>)}
    </div>
    {loading?<p role="status" className="mt-2 text-xs">Reading classes…</p>:<p className="mt-2 break-all text-xs">Source: {name}</p>}
    {error&&<p role="alert" className="text-xs text-critical">{error}</p>}
    <p className="mt-2 text-xs">{Object.entries(classes).map(([id,n])=>`${id}: ${n}`).join(', ')}</p>
    <p className="mt-2 text-xs text-ink-muted">These are the target classes for training. Source data and starting weights are preserved. Save at the top to keep this choice.</p>
  </Card>;
}
