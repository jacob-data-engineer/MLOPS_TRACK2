import {METADATA_CATEGORIES,MetadataTable} from './Track2CatalogMetadata';

function record(value:unknown):value is Record<string,unknown>{
  return !!value&&typeof value==='object'&&!Array.isArray(value);
}

export function CheckpointMetadata({metadata,registry}:{metadata:Record<string,unknown>;registry?:Record<string,unknown>}){
  const embedded=metadata.track2_metadata;
  const groups=record(embedded)&&record(embedded.groups)?embedded.groups:null;
  const raw=Object.fromEntries(Object.entries(metadata).filter(([key])=>key!=='track2_metadata'));
  const categories=groups?[...Object.keys(METADATA_CATEGORIES),...Object.keys(groups).filter(key=>!(key in METADATA_CATEGORIES))]:[];
  const exportDetails=record(embedded)?Object.fromEntries(Object.entries(embedded).filter(([key])=>key!=='groups')):null;
  return <div className="space-y-4">
    {groups?<>
      <p className="text-xs">These are the metadata categories embedded during export, in the same order as the export options. Missing categories are not inferred from other models.</p>
      <div className="overflow-auto"><table aria-label="Exported checkpoint metadata" className="w-full text-left text-sm">
        <thead><tr><th className="p-2">Category</th><th className="p-2">Recorded fields and values</th></tr></thead>
        <tbody>{categories.map(category=><tr key={category} className="border-t border-hairline">
          <th scope="row" className="w-1/4 p-2 align-top font-medium">{category}<span className="mt-1 block text-xs font-normal">{METADATA_CATEGORIES[category]}</span></th>
          <td className="p-2 align-top">{Object.hasOwn(groups,category)?<MetadataTable value={groups[category]}/>:<span className="text-xs">Not included in this checkpoint</span>}</td>
        </tr>)}</tbody>
      </table></div>
    </>:<p role="status" className="text-sm">This checkpoint has no readable grouped Track2 export metadata. Its original recorded fields are shown below.</p>}
    {exportDetails&&Object.keys(exportDetails).length>0&&<details><summary className="cursor-pointer font-medium">Export details</summary><MetadataTable value={exportDetails}/></details>}
    {!groups&&embedded!==undefined&&<section><h3 className="font-medium">Embedded metadata</h3><MetadataTable value={embedded}/></section>}
    {Object.keys(raw).length>0&&<section><h3 className="font-medium">Original checkpoint fields</h3><MetadataTable value={raw}/></section>}
    {registry&&<section><h3 className="font-medium">Current registry information</h3><MetadataTable value={registry}/></section>}
  </div>;
}
