import test from 'node:test';
import assert from 'node:assert/strict';
import {mkdir, writeFile, rm} from 'node:fs/promises';
import path from 'node:path';
import {createServer} from 'vite';
import {chromium} from 'playwright';

test('metadata download belongs to the current review, never an old experiment export', async () => {
  const root = process.cwd(), harness = path.join(root, `.review-download-${process.pid}.local`);
  await mkdir(harness);
  await writeFile(path.join(harness, 'index.html'), '<div id="root"></div><script type="module" src="./main.tsx"></script>');
  await writeFile(path.join(harness, 'main.tsx'), `import React from 'react';
    import {createRoot} from 'react-dom/client';
    import {Track2ComparisonExport} from '../src/components/Track2ComparisonExport';
    const rows=[{model_package_arn:'arn:1',group_name:'helmet',registry:'helmet',version:'1',status:'Approved',metrics:{}}];
    function App(){const [settings,setSettings]=React.useState({destination:'local',bucket:'',prefix:'',package_options:{include_model:false,include_images:false,include_metadata:true,metadata_groups:['Identity','File provenance'],format:'zip'}});
      window.changeSettings=()=>setSettings(s=>({...s,package_options:{...s.package_options,include_images:true}}));
      return <Track2ComparisonExport rows={rows} runs={{'arn:1':{run_id:'r1',run_number:97}}} autoSelect experimentId="e1" settings={settings} onChange={setSettings}/>;}
    createRoot(document.getElementById('root')).render(<App/>);`);
  let server, browser, releaseReview;
  const estimates=[], exports=[], downloads=[];
  const old={id:'old-full',label:'old full dataset',state:'ready',files:27137,bytes:7473243095,format:'zip',options:{experiment_id:'e1'}};
  const jobs=[old]; let delay=false;
  try {
    server=await createServer({root,server:{host:'127.0.0.1',port:0}}); await server.listen();
    browser=await chromium.launch({executablePath:process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE});
    const page=await browser.newPage();
    await page.route('**/track2/**', async route => {
      const req=route.request(), url=new URL(req.url());
      if(url.pathname.includes('/exports/estimate')) {
        estimates.push(req.postDataJSON());
        if(delay) await new Promise(resolve=>{releaseReview=resolve;});
        return route.fulfill({contentType:'application/x-ndjson',body:JSON.stringify({type:'complete',result:{estimated_bytes:1000,recommended_bytes:1100,files:0,unknown_files:0,unavailable_files:[]}})+'\n'}).catch(()=>{});
      }
      if(url.pathname.endsWith('/transfer')) {downloads.push(url.pathname);return route.fulfill({json:{ticket:'t1',total:1000}});}
      if(url.pathname.endsWith('/transfers/t1/file')) return route.fulfill({headers:{'Content-Disposition':'attachment; filename="metadata.zip"'},contentType:'application/zip',body:'zip'});
      if(url.pathname.endsWith('/transfers/t1')) return route.fulfill({json:{state:'transferred',total:1000,transferred:1000}});
      if(url.pathname.endsWith('/exports') && req.method()==='POST') {
        const body=req.postDataJSON(); exports.push(body);
        const job={...old,id:`new-${exports.length}`,label:'current metadata',format:body.format,files:0,bytes:1000,destination_uri:body.destination==='s3'?'s3://exports/metadata/':'',options:{...body,experiment_id:'e1'}};
        jobs.push(job);return route.fulfill({json:job});
      }
      return route.fulfill({json:{exports:jobs}});
    });
    await page.goto(`http://127.0.0.1:${server.httpServer.address().port}/${path.basename(harness)}/index.html`);
    await page.getByText('Previous exports (1)',{exact:true}).waitFor();
    assert.equal(await page.getByRole('button',{name:'Download ZIP',exact:true}).count(),0);
    await page.getByRole('button',{name:'Review selected packages',exact:true}).click();
    await page.getByRole('button',{name:'Export 1 package(s)',exact:true}).click();
    await page.getByRole('button',{name:'Download ZIP',exact:true}).click();
    assert.equal(exports[0].include_images,false); assert.equal(exports[0].include_model,false); assert.equal(exports[0].include_metadata,true);
    for(const field of ['include_images','include_model','include_metadata','metadata_groups','model_package_arns','format','destination','compression']) assert.deepEqual(exports[0][field],estimates[0][field]);
    assert.deepEqual(downloads,['/track2/catalog/exports/new-1/transfer']);
    await page.getByLabel('Actual images and labels',{exact:true}).check();
    assert.equal(await page.getByRole('button',{name:'Download ZIP',exact:true}).count(),0);
    await page.getByLabel('Actual images and labels',{exact:true}).uncheck();
    assert.equal(await page.getByRole('button',{name:'Download ZIP',exact:true}).count(),0);
    await page.getByLabel('Package destination',{exact:true}).selectOption('s3');
    await page.getByLabel('Export bucket',{exact:true}).fill('exports');
    await page.getByLabel('Package format',{exact:true}).selectOption('folder');
    await page.getByRole('button',{name:'Review selected packages',exact:true}).click();
    await page.getByRole('button',{name:'Export 1 package(s)',exact:true}).click();
    await page.getByText('s3://exports/metadata/',{exact:true}).waitFor();
    assert.equal(exports[1].format,'folder'); assert.equal(exports[1].include_images,false);
    assert.equal(await page.getByRole('button',{name:'Download ZIP',exact:true}).count(),0);
    delay=true;
    await page.getByRole('button',{name:'Review selected packages',exact:true}).click();
    await page.waitForFunction(()=>document.body.innerText.includes('Checking files'));
    while(!releaseReview) await new Promise(resolve=>setTimeout(resolve,10));
    await page.evaluate(()=>window.changeSettings()); releaseReview();
    await page.getByRole('button',{name:'Review selected packages',exact:true}).waitFor();
    assert.equal(await page.getByRole('button',{name:'Export 1 package(s)',exact:true}).count(),0);
    assert.equal(exports.length,2);
  } finally {
    releaseReview?.(); await browser?.close(); await server?.close();
    assert.equal(path.dirname(harness),root); await rm(harness,{recursive:true,force:true});
  }
});
