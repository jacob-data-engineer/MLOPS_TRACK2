import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdir, writeFile, rm, readFile, access } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { createServer } from 'vite';
import { chromium } from 'playwright';

const root=path.resolve(path.dirname(fileURLToPath(import.meta.url)),'..');
test('help guides cover valid diagrams and stable unique checklist identities',async()=>{
 const topics=JSON.parse(await readFile(path.join(root,'src/lib/helpWalkthroughs.json'),'utf8'));
 const ids=new Set();
 for(const topic of topics) for(const a of topic.articles){
  assert.ok(!ids.has(a.id));ids.add(a.id);
  if(a.visual) await access(path.join(root,'public/guides/illustrations',a.visual+'.png'));
  if(a.table){assert.equal(a.table.length,2);for(const row of a.table[1]) assert.equal(row.length,a.table[0].length);}
 }
 assert.equal(topics.filter(t=>t.stage!==null).length,5);
});

test('help follows page context, supports navigation, search, checklists and narrow screens',async()=>{
 const harness=path.join(root,`.help-workflow-${process.pid}.local`);
 await mkdir(harness);
 await writeFile(path.join(harness,'index.html'),'<div id="root"></div><script type="module" src="./main.tsx"></script>');
 await writeFile(path.join(harness,'main.tsx'),`import React from 'react';import {createRoot} from 'react-dom/client';import {BrowserRouter} from 'react-router-dom';import {Track2HelpPage} from '../src/routes/Track2HelpPage';import '../src/index.css';createRoot(document.getElementById('root')!).render(<BrowserRouter><Track2HelpPage/></BrowserRouter>);`);
 let server,browser;
 try{
  server=await createServer({root,server:{host:'127.0.0.1',port:0}});await server.listen();
  browser=await chromium.launch({executablePath:process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE});
  const page=await browser.newPage({viewport:{width:1280,height:1000}});
  const errors=[];page.on('pageerror',e=>errors.push(e.message));
  await page.addInitScript(()=>{sessionStorage.setItem('track2-help-origin-v2','/track2/data-preparation');localStorage.setItem('track2-help-checklist-v2','null');});
  const url=`http://127.0.0.1:${server.httpServer.address().port}/${path.basename(harness)}/index.html`;
  await page.goto(url);
  await page.getByRole('heading',{name:'Build the training dataset'}).waitFor();
  assert.equal(await page.locator('[aria-current="step"]').innerText().then(t=>t.includes('Prepare')),true);
  await page.getByRole('button',{name:/3\. Train/}).click();
  await page.getByRole('heading',{name:'Run one or more models'}).waitFor();
  assert.ok(page.url().includes('tab=training'));
  await page.goBack();await page.getByRole('heading',{name:'Build the training dataset'}).waitFor();
  await page.getByRole('checkbox').first().check();
  await page.getByRole('button',{name:'Review results',exact:true}).click();
  await page.getByRole('button',{name:'Prepare data',exact:true}).click();
  await page.getByRole('heading',{name:'Build the training dataset'}).waitFor();
  assert.equal(await page.getByRole('checkbox').first().isChecked(),true);
  await page.getByRole('button',{name:'Reset this checklist'}).click();
  assert.equal(await page.getByRole('checkbox').first().isChecked(),false);
  await page.getByLabel('Find help').fill('baseline');
  assert.ok(await page.getByRole('region',{name:'Help search results'}).locator('details').count()>0);
  await page.getByLabel('Find help').fill('no-such-topic-xyz');
  assert.match(await page.getByRole('status').innerText(),/0 matching/);
  await page.getByRole('button',{name:'Export models',exact:true}).click();
  await page.getByRole('heading',{name:'Package the result'}).waitFor();
  const image=page.locator('img').first();await image.waitFor();await image.evaluate(img=>img.decode());
  assert.equal(await image.evaluate(img=>img.naturalWidth>0),true);
  if(process.env.HELP_QA_DIR){await mkdir(process.env.HELP_QA_DIR,{recursive:true});await page.screenshot({path:path.join(process.env.HELP_QA_DIR,'help-desktop.png'),fullPage:true});}
  await page.setViewportSize({width:390,height:844});
  assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth),true);
  if(process.env.HELP_QA_DIR) await page.screenshot({path:path.join(process.env.HELP_QA_DIR,'help-mobile.png'),fullPage:true});
  await page.goto(url+'?tab=housekeeping');await page.getByRole('heading',{name:'Find the next useful check'}).waitFor();
  assert.equal(await page.locator('[aria-current="step"]').count(),0);
  await page.goto(url+'?tab=not-valid');await page.getByRole('heading',{name:'Build the training dataset'}).waitFor();
  assert.deepEqual(errors,[]);
 }finally{await browser?.close();await server?.close();assert.equal(path.dirname(harness),root);await rm(harness,{recursive:true,force:true});}
});
