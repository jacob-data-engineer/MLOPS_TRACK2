"""Editable content for the illustrated operator guide. Examples are illustrative."""
PAGES = []

def page(title, intro, *, visual=None, steps=(), sections=(), table=None, note=None, sources=()):
    PAGES.append(dict(title=title, intro=intro, visual=visual, steps=steps, sections=sections, table=table, note=note, sources=sources))

page('Track2 User Guide',
     'A practical guide to collecting labelled images, preparing a reproducible dataset, training YOLO models, comparing results and exporting a complete package. Follow the first run checklist, then use the task pages as a reference.',
     visual='workflow',
     sections=[('Who this is for', 'Operators who prepare datasets and run model experiments. You do not need to write SQL or Python for the main workflow. You do need access to the application, the relevant database, S3 folders and model registries.'),
               ('How to use this guide', 'Read pages 3 to 5 before starting. Each task page gives the screen to open, the action to take and the result to check. All interface pictures are simplified illustrations derived from the current code, not live screenshots. Example names, counts and scores are illustrative.'),
               ('Edition', '30 November 2026. Based on source commit d6e0ed4. The guide reflects removal of Training class source and the standalone Define a new Model Name card. New Model Names are created through checkpoint import. Current settings and permissions may differ between dev and production.')],
     note='Saving settings does not start a training run. Add to Queue submits work. The background worker must remain running for unattended jobs.', sources=['web/src/App.tsx','web/src/components/Layout.tsx'])

page('Find the task you need', 'The main navigation contains eight pages. Start with SQL Query if your images come from Track 1, or Data Preparation if your labelled images are already in S3.',
     table=(['Task', 'Pages'], [
         ['Understand controls and complete a first run','3–5'], ['Select and pull Track 1 frames','6–7'],
         ['Choose source folders and the golden set','8–9'], ['Group captures into weeks and apply retention','10–11'],
         ['Check class names and repair source mappings','12–13'], ['Understand model registries and import a model','14–15'],
         ['Choose data and save training variants','16–17'], ['Monitor the queue and configure schedules','18–19'],
         ['Read history and compare models','20–22'], ['Review packages and configure automatic exports','23–24'],
         ['Inspect checkpoints and use notifications','25'], ['Use secondary routes when needed','26'],
         ['Troubleshoot data and training problems','27–28'], ['Keep reproducible records and use the glossary','29'],
         ['Understand the evidence and review scope','30']]),
     sections=[('Normal route through the application', 'SQL Query → Data Preparation → Multi-Auto Training → Review & Metrics. Checkpoint Viewer, Schedules, Notifications and Help support that route.'),
               ('Pages outside the sidebar', 'Evaluation, Deploy & Inference, Lineage, Cost and the older export and schedule routes still exist. They are described separately on page 26 so you do not confuse them with the main workflow.')],
     sources=['web/src/App.tsx','web/src/components/Layout.tsx'])

page('Save and load settings', 'Use the saved-settings bar at the top of the page to keep a named setup. A loaded filename identifies the configuration you are editing; it is not a dataset version or a trained model.',
     visual='savebar',
     steps=['Confirm the environment and page. Check the dev or production build indication before changing settings.',
            'Load the relevant named setup, or use New to begin a new setup. Read the Loaded name before editing.',
            'Make the required changes. Use Save as when you want a separate setup rather than replacing the loaded one.',
            'Press Save and wait for success. Save captures page settings and registered card state. If a card reports an error, fix it and save again.',
            'For scheduled work, verify the displayed next run after saving. Simply opening a file or changing an input is not proof that a schedule is active.'],
     sections=[('Controls inside cards', 'Show and Hide expand or collapse details. Ask and Help explain the relevant area. The floating Loading data indicator means requests are still in flight; it is not an estimate of training completion.'),
               ('Settings are scoped', 'SQL, Data Preparation, training and export have their own settings. Saving one page is not a substitute for saving changes on another. Explicit actions such as Save as variant and Register baseline version also create records.')],
     note='When a newer build is reported, refresh the page before relying on new controls. If a save fails, do not assume every card was saved atomically.',
     sources=['web/src/lib/pageSave.ts','web/src/lib/pageSnapshot.ts','web/src/components/Track2PinnedBar.tsx','web/src/components/Layout.tsx'])

page('Understand the data and model objects', 'The same words appear throughout the application. Keeping these objects separate makes it much easier to explain a run or repeat it later.', visual='objects',
     table=(['Object','Meaning'],[
         ['Source folder','Original images and YOLO label files selected for collection or preparation.'],
         ['Central store','Durable combined data and preserved replay objects used to reconstruct recorded selections.'],
         ['Decayed working copy','Prepared training input after the selected retention and class mapping rules. It can be rebuilt.'],
         ['Dataset version','A recorded selection of image/label members and train/validation assignments.'],
         ['Model Name','The training model identity and ordered target classes; trained versions register under its architecture-specific group.'],
         ['Run and variant','A run groups an experiment. Variants are its independently trained settings, such as 1 and 50 epochs.'],
         ['Comparison baseline','A separately registered, named model evaluated alongside trained variants. It is not trained by that comparison.']]),
     note='A data.yaml describes paths and class names. It does not contain the images or bounding boxes. Label text files contain numeric class IDs and box coordinates.',
     sources=['src/ppe_pipeline_api/data/central_recipe.py','src/ppe_pipeline_api/chain/training_variants.py','src/ppe_pipeline_api/training/comparison.py'])

page('Complete your first training run', 'Use a small, already labelled dataset and one saved variant for your first operational check. This checklist describes the normal workflow; it does not guarantee a particular score or duration.',
     steps=['Collect data. In SQL Query choose the database and frame scope, then pull into the chosen S3 folder. Skip this if the labelled data already exists in S3.',
            'In Data Preparation, load or create a named setup. Select the training and validation sources, optional golden source, and optional pulled weeks.',
            'Choose the Central data store. Check dataset classes and source checks; resolve unknown or mismatched class meanings before combining.',
            'Save Data Preparation. Use Combine data sources when you want to prepare the combined store now. Check its completion or error message.',
            'Open Multi-Auto Training. Choose or import a Model Name and a registered starting version. Confirm its target classes.',
            'Choose freshly prepared data or a saved SQL dataset. If comparing a baseline, register/select it in Baseline Comparison and wait for the compatibility check.',
            'Enter a variant name, set its training parameters and click Save as variant. Select only that row for a single-model run.',
            'Save the named training setup, then click Add to Queue. Watch preparation, training and comparison as separate stages.',
            'Open Review & Metrics after completion. Review the available scores, select the model to export, review its package, then generate it.'],
     sections=[('Before you submit', 'Confirm the loaded setup, starting version, selected variants, data mode, expected classes and comparison baseline. Check that the S3 destination is the intended folder.'),
               ('What success looks like', 'The queue shows the submitted experiment, the variant eventually has a registered model version, and the completed record identifies its dataset. Comparison and export may finish later than training.')],
     note='For a single model, select one saved variant. The current Multi-Auto Training page uses the variant workflow rather than a separate single-run selector.',
     sources=['web/src/routes/Track2ModelsPage.tsx','web/src/components/Track2TrainingVariants.tsx'])

page('Select Track 1 frames', 'Open Track2 SQL Query. The normal selection interface generates a read-only query from your choices; you do not need to type SQL.', visual='sql',
     steps=['In Choose the frames, select the database. If it is stopped, use the available start control and wait until it is ready.',
            'Select the class and frame scope. All human-resolved, Ready for training and Test-grade only apply different eligibility rules.',
            'Review the returned thumbnails and label overlays. Use the page controls to inspect more frames, and check the counts for available labels.',
            'Review the class ID assignments where offered. IDs must be unique non-negative integers in the accepted range.',
            'Choose the training and validation percentages and destination before pulling. Include labels for supervised object-detection training.'],
     sections=[('What the frame count means', 'Returned frames are candidates, not a promise that every frame can be exported with labels. A frame without exportable boxes can be excluded. Read the final eligible, excluded and failed counts.'),
               ('Human review and labels', 'The normal preset query selects frames whose people have been resolved by humans. Different scope choices impose additional box requirements. A picture alone is not a labelled training example.')],
     note='Use the overlay and result counts to check annotation quality. A class name in a configuration does not prove that usable boxes exist in every image.',
     sources=['web/src/routes/Track2SqlPage.tsx','src/ppe_pipeline_api/data/sql_explorer.py','src/ppe_pipeline_api/data/sql_projection.py'])

page('Pull manually or check on a schedule', 'The SQL page has two related actions. Manual pull acts on the current selected frames. Check now and scheduled checks use the saved sensor settings to find eligible data and pull missing images or labels.', visual='pullprogress',
     table=(['Action','Use it when','What to check'],[
         ['Manual pull','You want the currently selected frames copied now.','Destination, label option, split and completion counts.'],
         ['Check now','You want to test the saved scheduled configuration immediately.','Saved destination and saved source; it may differ from unsaved controls.'],
         ['Scheduled check','You want recurring collection without the page open.','Enabled schedule, Singapore time, next check and recent checks.']]),
     steps=['Set % to train; the validation value changes to the complement. The actual split is deterministic, so a small dataset may not match the percentage exactly.',
            'Choose Into bucket and the folder. Save the page before using a scheduled check.',
            'Start the chosen action once. Read the progress phase, processed count, started time and elapsed time.',
            'Read the completed summary. Unchanged means the eligible files are already present; it does not mean a new training run was created.'],
     note='SQL collection does not start training. The SQL page no longer offers week sorting; Pull control in Data Preparation performs the week grouping. Stop is cooperative: wait for the stopped result rather than assuming a click has finished all in-flight copies.',
     sources=['web/src/routes/Track2SqlPage.tsx','web/src/components/Track2SqlSensorPanel.tsx','src/ppe_pipeline_api/data/sql_sensor.py','src/ppe_pipeline_api/data/sql_training_export.py'])

page('Choose training and validation folders', 'Open Data Preparation → Assemble a dataset. Select the folders that supply images and their corresponding label files. Keep evaluation images separate from training images.', visual='pairs',
     steps=['Select the source bucket and enable the selected folders source when it should contribute to the dataset.',
            'Add each training image folder. Supply its labels folder when it cannot be inferred from the normal images/labels layout.',
            'Add validation or evaluation folders separately. Do not point both sides to the same image collection.',
            'Review the dataset class mapping in its available configuration controls and the Central data store source checks.',
            'Save the Data Preparation setup. The selected folders become inputs to preparation; selecting them alone does not train a model.'],
     sections=[('Use these folders only', 'This choice makes the manually selected folders the data source and switches off the pulled-week/retention path. Check the dimmed cards to understand what is excluded. Optional golden-set inclusion has its own control.'),
               ('Correct pairing', 'An image and its YOLO label normally share a stem: images/train/frame001.jpg pairs with labels/train/frame001.txt. A label row begins with a numeric class ID followed by normalized box coordinates. Missing labels and intentional empty background labels are different conditions.')],
     note='Keep an independent test set outside the training and model-selection workflow. Repeatedly choosing a model using validation scores makes validation a selection set, not an untouched final test.',
     sources=['web/src/components/Track2DatasetAssemblePanel.tsx','web/src/routes/Track2DataPrepPage.tsx','src/ppe_pipeline_api/data/assemble.py'])

page('Prepare the golden source and central store', 'Use Pick Golden Set / Edge Cases for a curated image collection. The destination now follows the Central data store; there is no separate target bucket to fill in.', visual='central',
     steps=['Select the golden source bucket, image folder and optional explicit labels folder. Check the labelled-image count.',
            'Enable Split into train and val if required and set the training share. Image/label pairs stay together. Existing persisted assignments protect the split across repeated builds.',
            'In Central data store, choose the bucket and root folder. Confirm that the golden destination is shown under that root.',
            'Review Dataset classes and source checks, then save the Data Preparation setup.',
            'Click Combine data sources. The selected sources are collected into the store and the training working copy is prepared according to the configured retention and mapping rules.'],
     sections=[('Read the two locations', 'Store is the durable source for replay. Decayed copy is the working dataset used by preparation. The displayed counts are files, so an image plus its label can count as two files.'),
               ('Stopping a combine', 'Stop requests cancellation at safe checkpoints. Already copied store files remain. A stopped partial decayed copy is discarded; the next combine can reuse stored files. A successful combine is not a training submission.')],
     note='Do not delete the central store to reset a stalled screen. Historical reproduction depends on the preserved objects and SQL references.',
     sources=['web/src/components/Track2GoldenSetPanel.tsx','web/src/components/Track2CentralStorePanel.tsx','src/ppe_pipeline_api/data/combined_store.py','src/ppe_pipeline_api/data/central_recipe.py'])

page('Group files by their capture week', 'Open Data Preparation → Pull control. Select the input folders, a destination root, New week every, the dating rule and Week 1 ends on. Save before pulling.', visual='weeks',
     steps=['Choose Original capture date when the Track 1 capture timestamp should determine the week. SQL pulls save captured_at metadata on both the image and label.',
            'Set Week 1 ends on to the end of the initial backlog period. With 20 March 2026 and 7-day intervals, week 2 covers 21–27 March and week 3 covers 28 March–3 April.',
            'Enable Start a new week automatically if new week folders should be created. The backlog option controls whether data on or before the cutoff is collected into week 1.',
            'Save, then click Pull now. Check the actual per-week contents and any skipped or missing-date warnings.'],
     sections=[('Why one folder can still be correct', 'All captures may fall in one date interval, or all may be on/before the cutoff. Without a cutoff, files fall into the first week. Current week for all files intentionally groups the whole sweep together.'),
               ('Fallback and existing files', 'Files without capture metadata can use the configured filename or S3 timestamp fallback. SQL files explicitly marked as missing their capture date are skipped for review. Changing the cutoff does not automatically move files already filed; repeated pulls deduplicate existing data. Ask for a controlled repair if historical weeks are wrong.')],
     note='S3 LastModified is not rewritten to the historical capture date. Retention follows the resulting week grouping, so verify placement before relying on decay.',
     sources=['src/ppe_pipeline_api/pull_control.py','src/ppe_pipeline_api/data/sql_training_export.py','docs/sql-capture-dates.md','web/src/components/Track2PullControlPanel.tsx'])

page('Choose weeks and apply retention', 'In Selection weeks, inspect the training, validation and paired-image counts for each week. Retention determines how much older training data contributes to the next prepared dataset.', visual='retention',
     steps=['Confirm the root folder matches Pull control. Reload or wait for the next refresh after a pull.',
            'Select the weeks intended for training. Check that the paired counts are plausible before preparing the run.',
            'Open Retention and choose whether decay is enabled. Set how many newest weeks remain at full strength.',
            'Choose Compounding or Linear, then set the weekly decay rate. If enabled, set the minimum share and minimum-image floor.',
            'Review the retention forecast and any class coverage warnings. Save the configuration and prepare the dataset.'],
     sections=[('Example', 'With one newest week kept in full and 10% compounding decay, the shares before floors are 100%, 90%, 81% and 72.9% for successively older weeks. Linear decay at the same rate gives 100%, 90%, 80% and 70%. Actual retained counts depend on week size and the floor settings.'),
               ('What decay changes', 'Age counts nonempty collection weeks backwards from the newest collection, not calendar weeks from today. Empty weeks do not age the other collections. Decay changes the selected working training copy. It is not a request to erase the durable central-store history. A coverage warning identifies a possible shortage of examples; it does not invent extra examples or automatically guarantee each class is well represented.')],
     note='Read the recorded train/validation selection for the run. Do not assume the forecast is the final image count or that changing retention changes an already preserved run.',
     sources=['web/src/components/Track2AutoTrainingPanel.tsx','web/src/components/Track2RetentionPanel.tsx','src/ppe_pipeline_api/data/retention.py','src/ppe_pipeline_api/data/retention_quality.py'])

page('Check the source classes', 'Open Central data store → Dataset classes and source checks. This panel compares the source mappings with the configured dataset classes.', visual='classcheck',
     steps=['Save changes to source locations and dataset settings first, then click Check classes.',
            'Read Expected at the top. This is the shared dataset mapping that the sources need to align with.',
            'Read each source row and its evidence path. The checker prefers data.source.yaml, then data.yaml, when available.',
            'If YAML is unavailable, inspect the label-scan note. It reports sampled IDs, unreadable files and invalid lines; the normal scan can check up to 200 label files.',
            'Resolve the highlighted differences or unknown mappings before combining. Use the editor on the next page when a source has different IDs or supplied class names.'],
     table=(['Result','Interpretation'],[
         ['Match','The checked YAML class IDs and names match the configured mapping. This is not an image-quality audit.'],
         ['Mapping unavailable','A trustworthy class-name mapping could not be read.'],
         ['IDs read from labels','The scan found numeric IDs. Names shown from saved settings are not independently verified by the labels.'],
         ['User supplied source names','The editor supplies the source meaning; original source files remain unchanged.']]),
     note='A label line beginning with 0 cannot tell you whether 0 means helmet or person. Confirm its meaning from the dataset owner or trustworthy source metadata.',
     sources=['web/src/components/Track2CentralClasses.tsx','src/ppe_pipeline_api/data/label_class_inspection.py'])

page('Edit and save class ID mappings', 'Use Edit source class IDs when a source uses a different numeric order or needs an independently supplied class name. The shared target mapping remains the reference.', visual='mapping',
     steps=['Expand Edit source class IDs. Locate the exact source path and click Edit mapping.',
            'Use Scan label IDs to inspect observed IDs and counts. Check whether the scan is partial.',
            'Edit that source’s class name independently when necessary. This does not rename the other sources or the shared dataset classes.',
            'Enter a target as an existing ID, an exact existing name, or both, such as 0 helmet. A value such as 0 helmets is rejected if target 0 is named helmet.',
            'Leave an ID blank only when it is truly unused. Preparation stops if a processed label actually uses an unmapped or unused ID.',
            'Click Save class mappings and verify the saved message and named Data Preparation setup. Use the top Save when requested. Recheck, then combine again to apply the mapping.'],
     sections=[('Example', 'Source 0 person → target 2 person; source 1 helmet → target 0 helmet. Only the rebuilt training labels receive these target IDs. Source labels and images stay as they were.'),
               ('Shared week folders', 'When multiple pull sources share the same week folders, their saved ID mappings must agree. Preparation refuses incompatible mappings in that shared output because it cannot safely reinterpret the same ID in two ways.')],
     note='Typing a new name into a target field does not create a new target class. If the dataset’s target list changes, review and save the source mappings again.',
     sources=['web/src/components/Track2CentralClasses.tsx','web/src/lib/classMappingInput.ts','src/ppe_pipeline_api/data/source_class_mapping.py'])

page('Understand the three model roles', 'Training has a starting checkpoint, a destination Model Name and an optional comparison baseline. They can refer to related weights but remain separate identities.', visual='registries',
     table=(['Role','Where to choose it','What it does'],[
         ['Starting model','Train on an existing model','Provides the weights from which every selected variant starts.'],
         ['Training Model Name','Your Model Names','Defines the target classes and the registry group for trained versions.'],
         ['Comparison baseline','Baseline Comparison','Provides a fixed model to evaluate against the trained variants. It is not fine-tuned by the comparison.']]),
     sections=[('Why FAKECAD IT can appear twice', 'A training entry named FAKECAD-IT can exist under a training registry such as yolo11s-fakecad-it-detector. A comparison entry named FAKECAD IT BASELINE has a separate named baseline registry. Seeing the training entry does not mean the baseline was registered there.'),
               ('Register a separate baseline', 'Expand Baseline Model registry. Choose Upload .pt file or Existing registered model, supply Baseline name, then register it. Select that named version under Baseline Model version and save the training setup. The baseline registration preserves its source provenance while using its own display name and registry identity.')],
     note='Selecting a starting checkpoint does not automatically select the intended comparison baseline. Confirm both controls before queueing, especially after loading an older preset.',
     sources=['web/src/components/Track2BaselineComparison.tsx','src/ppe_pipeline_api/training/comparison.py','src/ppe_pipeline_api/chain/training_variants.py'])

page('Import a checkpoint and choose target classes', 'Open the checkpoint import area in Multi-Auto Training. You can upload a .pt file, select one in S3 or use an available stock YOLO release. The separate Define a new Model Name card is no longer shown for creating new models.', visual='import',
     steps=['Choose the source and model size, then select the checkpoint. In S3, select the actual .pt file rather than only its containing folder.',
            'Read the checkpoint classes. Review the displayed IDs, names and architecture notice.',
            'Use the classes in this file to register its existing class set, or use the loaded Data Preparation classes to define training targets.',
            'When using Data Preparation classes, select the required classes in that list. Selected names follow dataset order and receive model IDs starting at 0.',
            'Name and register the model through the import controls. Then select its Model Name and registered starting version for the run.'],
     sections=[('Six data classes and a three class model', 'If the target Model Name contains helmet, gloves and person, preparation filters the other dataset boxes and remaps the selected class IDs for that model. Images with no selected boxes may remain as negative examples. The full source dataset is preserved.'),
               ('A different checkpoint taxonomy', 'Choosing new target names does not make existing weights detect those objects immediately. A checkpoint with a different taxonomy is a training seed and needs training on the new targets. It must not be treated as an already compatible comparison model merely because its names were edited.')],
     note='The removed Training class source card is not part of this workflow. The selected Model Name supplies training target classes; checkpoint import can create that Model Name from the chosen Data Preparation subset.',
     sources=['web/src/components/Track2ImportCheckpointPanel.tsx','src/ppe_pipeline_api/data/assemble.py','src/ppe_pipeline_api/routers/track2_models.py'])

page('Choose fresh or recorded training data', 'In Start the training run, choose whether to prepare current sources or reuse a saved SQL dataset. These answer different questions.', visual='replay',
     table=(['Choice','Use it for','Behavior'],[
         ['Freshly prepared data','Training with the latest selected sources and retention settings.','Preparation builds a new shared selection and records it before training.'],
         ['Saved SQL dataset','Repeating or comparing settings on a recorded image selection.','The system reconstructs the recorded members and split from preserved data.']]),
     steps=['Check the loaded Data Preparation setup when using fresh data. For a saved dataset, select the intended recorded version.',
            'Read the image counts and dataset identity where available. A folder path alone is not evidence of an identical selection.',
            'Queue the run. Preparation preserves the selection and training inputs once for reuse by its variants.',
            'If reconstruction fails because data is missing or changed, resolve the reported files. Do not substitute current source folders and call it the same dataset.'],
     sections=[('What SQL keeps', 'The catalog records dataset membership, split, metadata and references to preserved image/label objects, alongside run and model identities. Image bytes remain in storage. SQL records alone cannot recreate files that have been deleted from all preserved locations.'),
               ('Repeatability limits', 'A recorded dataset allows the same data to be reconstructed. Exact model weights can still differ with runtime versions, hardware or nondeterministic training operations. Preserve the seed and complete settings as well.')],
     note='Older datasets without a valid permanent replay recipe can be refused. Treat that as missing reproduction evidence rather than silently using a different dataset.',
     sources=['src/ppe_pipeline_api/chain/prepared_training.py','src/ppe_pipeline_api/data/saved_training.py','src/ppe_pipeline_api/data/central_recipe.py','src/ppe_pipeline_api/training/reproducibility.py'])

page('Save one or several training variants', 'Use Save training setups as variants to compare training settings within one run. Every selected variant starts independently from the same starting model and uses the shared dataset.', visual='variants',
     steps=['Choose the Model Name, architecture, registered starting version and data mode before saving a variant.',
            'Enter a variant name such as Epoch1. Set epochs, image size, batch, seed, patience and any advanced parameters in the variant editor.',
            'Click Save as variant. Saving the variant writes a configuration; it does not start training.',
            'Change the settings and save another named variant if needed. Use Edit and Update variant to replace a selected configuration, or Save as new variant to keep both.',
            'Tick one row for a single-model run, or several rows for an experiment. Review highlighted parameter differences.',
            'Save the page for future scheduled use, then click Add to Queue to submit the selected saved variants. Unsaved parameter edits are not included.'],
     sections=[('Common settings to understand', 'Epochs are training passes through the data. Batch controls examples per update and affects memory. Image size affects detail and cost. Seed records the random initialization choice. Learning-rate and augmentation settings can use decimal values where supported.'),
               ('Limits and names', 'The variant editor permits up to 20 saved variants. This is separate from the ordinary training queue’s 10-entry capacity; experiment variants are submitted progressively. A variant name should describe the intended difference, not imply a result that has not happened.')],
     note='Epoch50 does not continue after Epoch1 in this experiment workflow. Both start from the same preserved starting weights.',
     sources=['web/src/components/Track2TrainingVariants.tsx','src/ppe_pipeline_api/chain/training_variants.py','src/ppe_pipeline_api/training/track2_shared.py'])

page('Read progress and stop work', 'After Add to Queue, look at Waiting for preparation and Experiment queue as well as the individual training queue. Preparation can exist before a training job is submitted.', visual='queue',
     steps=['Find the run and inspect its current stage. Typical stages include pulling sources, building the dataset, preserving inputs, training each variant and comparing models.',
            'Read each progress bar independently. A completed preparation step does not mean training is complete. Training percentage uses completed epochs; some stages have no measurable total.',
            'Check the variant status and registered-model column. A registered model appears after that variant succeeds and registration finishes.',
            'Use the relevant Stop control if necessary. Stop All requests cancellation of preparation, queued work, training and comparisons in the environment shown.',
            'Wait for a terminal status. Running requests can take time to stop, and a browser refresh does not cancel a server job.'],
     table=(['Status appearance','Meaning'],[
         ['Green','A completed successful state; read whether it refers to training, comparison or export.'],
         ['Yellow or amber','Pending, preparing, running, checking or not evaluated; inspect the text.'],
         ['Red','Failure, cancellation or stopped work; inspect the error and affected stage.'],
         ['Ready beside Stop All','The controls have checked the queue and it is idle/ready; it is not a guarantee that every dataset is valid.']]),
     note='The experiment view polls about every 5 seconds. Other panels use different intervals. Network delay and backend reporting can add latency; a percentage is not a promised finish time.',
     sources=['web/src/components/Track2ExperimentRuns.tsx','web/src/components/TrainingStopAll.tsx','web/src/components/RunStatusBadge.tsx','src/ppe_pipeline_api/chain/training_control.py'])

page('Schedule training and verify the calendar', 'Configure recurring training in the Multi-Auto Training saved-settings area. The schedule uses saved model, data and variant choices, so save those together before relying on unattended operation.',
     visual='schedules',
     steps=['Load the intended training setup. Select the starting version, data settings, comparison baseline and variants.',
            'Choose On a schedule, the interval in days, the time in Singapore time and an optional start date.',
            'Save and read the next-run time. Saving after today’s selected time moves the next occurrence forward.',
            'Open Track2 Schedules. Inspect the training, SQL and export events and the selected saved files.',
            'Read each event’s loaded/enabled indication. A saved configuration shown as Not loaded is a forecast of what it would do, not a promise that it will execute.',
            'When the time arrives, check preparation records and the experiment queue. A busy resource can delay actual GPU training.'],
     sections=[('Independent clocks', 'SQL scheduled checks collect data. Training schedules prepare and queue experiments. Export schedules produce packages. One clock succeeding does not prove the others were enabled.'),
               ('Closing the browser', 'The persistent worker executes supported background jobs without the page open. The app/worker and required services must remain available. After downtime, inspect last-result and next-run fields instead of assuming every missed interval was replayed.')],
     note='The Schedules page is a view, not a replacement for the controls that own each schedule. It normally refreshes about once a minute.',
     sources=['web/src/components/Track2PinnedBar.tsx','web/src/routes/Track2ScheduledPage.tsx','src/ppe_pipeline_api/chain/retrain_schedule.py','src/ppe_pipeline_api/chain/background_worker.py'])

page('Read a run and its history', 'History initially loads the latest three runs, with variants grouped under one run number. Use Load 5 more runs for older history.', visual='history',
     steps=['Open a run row. Read the status, submission time and training/validation image counts where recorded.',
            'Review Common training parameters once, then compare the per-model rows for differing settings.',
            'Read the comparison baseline row after the variants. Its name identifies the separately selected comparison model; it does not have training epochs.',
            'Expand Dataset and source details or individual audit records when investigating an exact input, timestamp or internal job identity.',
            'Use the matching run in Review & Metrics for its comparison and export. Do not choose a model only because its version number is highest.'],
     sections=[('Run numbers and model versions', 'The run number groups an experiment. Each resulting model has a registry version, and internal jobs retain audit IDs. Those identifiers serve different purposes. History is ordered by descending displayed run number; it is not a claim that every number is visible or contiguous.'),
               ('Missing historic fields', 'Not recorded means the historical record did not contain that value. Not measured means no usable metric was recorded. Neither means zero images or a score of zero. A stopped variant may have no registered model even when another variant in the same run succeeded.')],
     note='History deletion is not a harmless display filter: the backend can delete the associated registered model version. Read the confirmation carefully and keep records needed for reproduction.',
     sources=['web/src/components/Track2TrainingAuditPanel.tsx','web/src/components/ExperimentHistory.tsx','web/src/lib/trainingHistory.ts','src/ppe_pipeline_api/routers/track2_models.py'])

page('Compare recorded scores and shared evaluations', 'Open Review & Metrics. Choose the comparison mode that matches your question. Recorded training scores can be shown without a baseline, but they are not automatically a controlled evaluation on identical data.', visual='scores',
     table=(['View','What it answers'],[
         ['Compare with baseline','How the models in a selected experiment compare on its shared recorded validation data, when that evaluation completed.'],
         ['Compare across models','How selected registered models’ available recorded metrics look side by side. Read dataset and class warnings.'],
         ['Recorded training scores','What each training/evaluation record already contains. Missing values remain Not measured.']]),
     steps=['Choose the experiment or model versions. Select the models and metric fields you want to see.',
            'Read the dataset-version and class-set warnings before ranking scores. Different data or classes can make scores incomparable.',
            'Use the table and horizontal bars to inspect available values. No baseline is required to view two trained models’ recorded scores.',
            'For a completed shared comparison, inspect the ranking, baseline differences and per-class results.',
            'If the comparison is failed or missing, inspect the error. Use an available retry action after fixing its cause; do not interpret a blank baseline as a zero score.'],
     note='A rise from 40% to 45% is +5 percentage points. It is not +5% relative improvement. Per-class recall can expose failures hidden by a better overall mAP.',
     sources=['web/src/routes/Track2MetricsPage.tsx','web/src/components/Track2ExperimentRuns.tsx','web/src/components/Track2VariantResults.tsx','web/src/components/Track2BaselineChart.tsx'])

page('Check baseline compatibility and interpret metrics', 'A comparison baseline must genuinely detect the target class names. A starting checkpoint can be adapted through training, but a baseline is evaluated as it is.', visual='compatibility',
     table=(['Metric or check','How to read it'],[
         ['Class match','The expected and model class meanings agree. Different numeric orders can be remapped by name.'],
         ['Missing class','The model has no matching output for a required class; resolve before comparison.'],
         ['Precision','Of the detections counted as positive, how many were correct.'],
         ['Recall','Of the labelled objects, how many were found.'],
         ['F1','A balance of precision and recall at the evaluation operating point.'],
         ['mAP50','Average precision at IoU 0.50.'],
         ['mAP50 to 95','Average precision across stricter IoU thresholds; commonly shown as mAP50-95.'],
         ['False detections and misses','Lower is better. Inspect individual classes as well as totals.']]),
     sections=[('Green and red panels', 'Green means the checked classes match. Red means the displayed model is incompatible. If two panels differ, read their model names: they may refer to different saved versions. Very light pink highlights missing or differing rows.'),
               ('Approval is separate', 'A training success, class match, comparison result and registry approval are different facts. Approval/rejection controls change registry state; exporting a package does not by itself approve or deploy a model.')],
     note='Renaming an existing checkpoint’s class labels is not a valid way to make an incompatible baseline comparable. Select the correct trained model or train one for the required targets.',
     sources=['web/src/components/BaselineClassWarning.tsx','src/ppe_pipeline_api/training/comparison.py','src/ppe_pipeline_api/training/comparison_runner.py','src/ppe_pipeline_api/routers/track2_review.py'])

page('Review and export model packages', 'In the experiment export area or Model export, select the exact model versions and package items. Review availability before generating an export.', visual='package',
     steps=['Tick the baseline and/or successful variants you want. Choose a ranking metric if helpful; missing scores are unranked.',
            'Choose Model (.pt), Actual images and labels, and Metadata as required. Expand metadata categories if you need a narrower record.',
            'Choose Download ZIP to this computer or S3 bucket and folder. For S3, choose ZIP or files directly into a folder, and a ZIP compression level when relevant.',
            'Click Review selected packages. Wait for the availability check, file totals and size estimate.',
            'Read the consolidated missing/changed-file report. If allowed, explicitly choose Proceed with available files only; the package will be incomplete and its manifest will record omissions.',
            'Start the export using the action shown after review. Watch its progress and open the final download or S3 location. Save the page if you want to reuse these package settings.'],
     sections=[('Shared experiment data', 'An experiment export puts selected models into one package with one shared copy of that experiment’s data. Separate models exported outside an experiment can receive separate packages. Do not assume all exports deduplicate across unrelated runs.'),
               ('Blocking problems', 'Missing model checkpoints and inaccessible files can block export instead of offering a partial package. Compression estimates are sampled projections and do not measure free disk space. Already compressed images may shrink little.')],
     note='An experiment export uses its preserved dataset and split, including baseline exports. It does not substitute the current Data Preparation selections.',
     sources=['web/src/components/Track2ComparisonExport.tsx','src/ppe_pipeline_api/data/experiment_export.py','src/ppe_pipeline_api/data/export_review_stream.py','src/ppe_pipeline_api/data/catalog_view.py'])

page('Set automatic exports', 'Two automatic export workflows exist. Use the experiment watcher for packages after a run finishes, or the Model export schedule for recurring selection of a best model.',
     table=(['Workflow','Set it up','What triggers it'],[
         ['Experiment Auto export','Choose S3 package options, tick Auto export and use the top Save.','Current unfinished and future runs reaching an eligible completed state.'],
         ['Model export Auto','Choose Best of compared models or Best for a Model Name, configure a schedule and save/enable it.','The saved recurring export time.'],
         ['Previous registration watcher','A legacy watcher may be shown explicitly if still active.','New registry events under its older saved rules; it is independent of the newer controls.']]),
     steps=['For an experiment watcher, choose all successful variants, the original baseline or the highest-ranked candidate option.',
            'Set the destination, package contents and compression, then save at the top of Review & Metrics. Loading settings alone does not apply the watcher.',
            'Check Latest auto export for the run number, state, progress, destination or waiting reason.',
            'For scheduled Model export, review the exact candidate scope and criterion, set the interval and Singapore time, then use Save and enable schedule.'],
     sections=[('Highest ranked is conditional', 'The experiment watcher requires a shared comparison score for every available candidate before picking a winner. It does not mix recorded training scores with shared evaluation scores. If the comparison is unavailable, it can remain waiting.'),
               ('Scope and stopping', 'The experiment watcher is not restricted to the run currently displayed. Older already-completed runs are not automatically backfilled. Disabling a watcher or schedule does not cancel an export already running; inspect that export’s own control.')],
     note='Supported auto exports run on the persistent worker with the page closed. If nothing starts, check enabled state, saved destination, run eligibility and the last error before retrying manually.',
     sources=['web/src/components/ExperimentAutoExport.tsx','web/src/components/Track2AutoExportPanel.tsx','src/ppe_pipeline_api/chain/experiment_auto_export.py','src/ppe_pipeline_api/training/export_schedules.py'])

page('Inspect checkpoints and use notifications', 'Checkpoint Viewer is the quickest way to inspect what a .pt file says it detects. Notifications and Help support monitoring without changing the trained model.',
     visual='checkpoint',
     steps=['Open Track2 Checkpoint Viewer. Choose From my PC, From S3 bucket or Registered model.',
            'Select the actual checkpoint and click Inspect checkpoint. Read its class ID/name table and recorded metadata.',
            'Use Refresh models if a recently registered version is missing. Read a load error separately from an empty registry.',
            'In Notifications, add the intended email subscriber and select the event types. The recipient must confirm the subscription email before delivery begins.',
            'Use Track2 Help, the Help chat or a card’s Ask control for context. Give the run number, page, status and exact error when reporting a problem.'],
     sections=[('Inspection is read only', 'Checkpoint inspection does not train, register or modify a model. The viewer accepts .pt uploads up to the displayed 512 MB limit and says uploaded inspection files are not saved.'),
               ('Notification filters', 'Training and export start/end/error events can be selected per subscriber. Some general alerts and pull summaries are not restricted by those event filters. Email delivery is not the source of truth for job state; check the run or export record.'),
               ('Using Help responsibly', 'An explanation in Help is not evidence that a job ran. Check the visible state, recorded result and artifact link. Avoid pasting credentials into a help question.')],
     sources=['web/src/routes/Track2PtViewPage.tsx','web/src/routes/Track2NotificationsPage.tsx','web/src/components/HelpChat.tsx','src/ppe_pipeline_api/notify.py'])

page('Secondary pages outside the sidebar', 'These routes remain in the application for specialist or older workflows. Open them only for the specific task shown; their controls are not interchangeable with the main experiment workflow.',
     table=(['Route under the app address','Purpose and important distinction'],[
         ['/track2/eval','Queue a standalone evaluation and read results. The page warns that it temporarily occupies the selected size’s endpoint. Review this before starting.'],
         ['/track2/deploy','Deploy an approved registered version or supported S3 weights, then use the inference queue. This changes a serving endpoint and is separate from model training.'],
         ['/track2/lineage','Inspect baseline registrations and training lineage. Use it to trace origin, not to select current training data.'],
         ['/track2/export','Older approved-checkpoint export route. Use Review & Metrics for current complete experiment packages.'],
         ['/track2/cost','View recorded service usage and costs. Published-rate estimates and billing-service data can differ in freshness and scope.'],
         ['/track2/schedule','Older schedule workflow. Use the main training controls and Track2 Schedules for the normal workflow.'],
         ['/track2/synthetic','A Coming soon screen, not an available image-generation workflow.'],
         ['/track2/models','The older standard training route. The normal sidebar entry is Multi-Auto Training.']]),
     sections=[('Deploy and inference procedure', 'Confirm the target environment and endpoint, choose the intended model, then read the deployment state until ready. Select input images and output location for inference. Inspect the output and endpoint state rather than assuming a successful training job is already serving.'),
               ('Route aliases', 'Older review and catalog links redirect to Review & Metrics. Experiments redirects to Multi-Auto Training, and inference redirects to Deploy & Inference.')],
     note='This guide does not recommend enabling older schedules alongside the normal training schedule. Two enabled workflows can submit unrelated jobs and compete for resources.',
     sources=['web/src/App.tsx','web/src/routes/Track2EvalPage.tsx','web/src/routes/Track2DeployPage.tsx','web/src/routes/Track2SyntheticPage.tsx','web/src/routes/Track2CostPage.tsx'])

page('Troubleshoot data preparation', 'Start with the visible message and the exact saved configuration. The safest diagnosis distinguishes collection, week routing, combination and training preparation.',
     table=(['Symptom','What to check and do'],[
         ['All images in one week','Check cutoff, interval and dating rule. Inspect capture metadata and the actual date range. Existing filed objects are deduplicated, not automatically reclassified.'],
         ['No labels found','Confirm the labels prefix, matching filename stems and case. Verify that files really exist. YAML names alone do not supply boxes.'],
         ['Mapping unavailable','Look for data.source.yaml or data.yaml at the source root. A label scan can establish IDs but not their meaning. Supply a verified mapping.'],
         ['Unknown target 0 helmets','The target name must exactly match configured target 0. Correct the target text or deliberately update the shared mapping and review all source mappings.'],
         ['A scheduled check copied nothing','Read Unchanged, excluded and failed counts. Check saved source/destination and whether the eligible files already exist.'],
         ['Combine stopped','Wait for stopped status. Stored files remain, but the partial working copy is removed. Re-run combine or the intended preparation after checking settings.'],
         ['Counts differ across panels','Identify whether the unit is frames, paired images, files, selected members or retained examples. Images and labels can count separately.'],
         ['Deletion seems like the only reset','Do not delete central-store or source folders as a UI reset. Use refresh, inspect the failed stage and plan a scoped repair.']]),
     sections=[('Information to provide when escalating', 'Page and environment; loaded preset; source and destination prefixes; cutoff and dating rule; run/job ID; start time; last progress counts; exact error. Do not include passwords or access keys.'),
               ('A real result versus a forecast', 'Waiting to be pulled describes what a future pull would copy. A week forecast describes date ranges. Only the completed pull result and actual object counts establish what was written.')],
     sources=['src/ppe_pipeline_api/pull_control.py','src/ppe_pipeline_api/data/sql_sensor.py','src/ppe_pipeline_api/data/source_class_mapping.py','web/src/components/Track2CentralStorePanel.tsx'])

page('Troubleshoot training and export', 'A run can succeed in training but fail during comparison or export. Diagnose the failed stage rather than restarting the entire workflow immediately.',
     table=(['Symptom','What to check and do'],[
         ['Add to Queue disabled','Choose a registered starting version, valid data mode/dataset and at least one saved selected variant. Resolve any required baseline class check.'],
         ['Scheduled run missing from the GPU queue','Check Waiting for preparation and Experiment queue first. Confirm the active saved schedule and next-run time.'],
         ['Variant failed before training','Read its error and queue/preparation record. Fix the cause and use Retry variant where offered; do not assume any epochs completed.'],
         ['No baseline metrics','Confirm the actual baseline selected in that run, class compatibility and comparison state. A training score is not a baseline evaluation.'],
         ['Unavailable saved version','The saved identity is absent or inaccessible in the current registry/environment. Refresh, check permissions or deliberately select a valid replacement for future runs.'],
         ['Checking availability takes time','Package review checks objects and may sample compression. Watch its progress; do not repeatedly launch duplicate reviews or exports.'],
         ['Auto export did not fire','Check that the watcher was saved/enabled, the run is eligible and shared scores exist when highest-ranked-only is used. Read the waiting reason.'],
         ['Stop still says Stopping','Cancellation waits for safe checkpoints or cloud job termination. Inspect the latest state and error; a disabled button does not prove the worker has stopped.']]),
     sections=[('Loading is not running', 'Loading data refers to API requests. Ready refers to queue readiness. Preparing refers to dataset/input work. Running refers to the job’s current execution state. Read the nearest label and the run number together.'),
               ('Refresh without duplicating work', 'A page refresh reconnects to supported persisted jobs. Check current records before submitting again. Completed results and preserved data remain available after ordinary cancellation.')],
     sources=['web/src/components/Track2ExperimentRuns.tsx','web/src/components/Track2ComparisonExport.tsx','src/ppe_pipeline_api/chain/training_variants.py','src/ppe_pipeline_api/chain/experiment_auto_export.py'])

page('Keep a reproducible record', 'Before handing a model to another person, record which model it is, how it was trained, which data it used and what its evaluation actually measured.',
     steps=['Record the run number and variant name, model registry group/version and the named comparison baseline where used.',
            'Record the dataset version, training/validation counts and preserved member references. Keep central-store replay objects available.',
            'Keep complete training parameters, seed, starting checkpoint identity and class mappings. A named settings file alone is not a frozen dataset.',
            'Keep the shared comparison report and note any absent baseline or mismatched evaluation data.',
            'Export the required model, images/labels and metadata. Check the final manifest for missing/changed files and confirm the actual destination.',
            'Document any approval or deployment separately from training and export.'],
     table=(['Term','Plain meaning'],[
         ['Checkpoint or .pt','Saved model weights and potentially embedded model metadata.'],
         ['Class ID','The numeric index used in annotation and prediction records.'],
         ['data.yaml','Dataset paths and the ordered class-name mapping.'],
         ['S3 prefix','The folder-like beginning of an object key; not a local drive path.'],
         ['Registry version','A numbered model package inside one registry group.'],
         ['Manifest','The package’s inventory and provenance, including recorded omissions.'],
         ['IoU','Overlap between a predicted box and a labelled box.'],
         ['Seed','A recorded input to random processes; useful for repeatability but not a guarantee of identical weights.']]),
     note='Do not assume the highest model version is the best model. Use appropriate shared evaluation evidence and the intended deployment requirements.',
     sources=['src/ppe_pipeline_api/data/catalog.py','src/ppe_pipeline_api/data/central_recipe.py','src/ppe_pipeline_api/training/reproducibility.py','src/ppe_pipeline_api/data/experiment_export.py'])

page('Guide scope and evidence', 'This guide is grounded in the repository as of 30 November 2026. It documents user-visible behavior, including current limitations, rather than promising untested outcomes.',
     table=(['Area reviewed','Primary implementation'],[
         ['Navigation and saved settings','App.tsx; Layout.tsx; pageSave.ts; pageSnapshot.ts; Track2PinnedBar.tsx'],
         ['SQL selection and background pulls','Track2SqlPage.tsx; sql_explorer.py; sql_projection.py; sql_sensor.py; sql_training_export.py'],
         ['Sources and weekly preparation','Track2DataPrepPage.tsx; pull_control.py; golden_set.py; combined_store.py; retention.py'],
         ['Class checks and rewriting','Track2CentralClasses.tsx; classMappingInput.ts; source_class_mapping.py; assemble.py'],
         ['Model identity and comparison','Track2BaselineComparison.tsx; comparison.py; comparison_runner.py'],
         ['Training and replay','Track2ModelsPage.tsx; training_variants.py; prepared_training.py; central_recipe.py'],
         ['History and metrics','Track2TrainingAuditPanel.tsx; ExperimentHistory.tsx; Track2MetricsPage.tsx'],
         ['Export and automation','Track2ComparisonExport.tsx; experiment_export.py; experiment_auto_export.py; export_schedules.py']]),
     sections=[('Review method', 'All tracked code/configuration files were inventoried, with file hashes and Python definitions recorded in the companion source inventory. Reachable pages and their relevant backend paths were traced for this guide. This is not a line-by-line security audit or an exhaustive test of every operational branch.'),
               ('Visual and live verification limits', 'The browser connector was unavailable during authoring. Pictures are code-derived illustrations with sample data, not screenshots of a running job. No pulls, training runs, model registrations or exports were started to create the examples. The Word document is rendered and checked for layout before delivery.'),
               ('Keeping this guide current', 'The editable content and build script are kept in the repository. Recheck UI labels, saved-settings behavior and backend rules when those components change. Local operational details and current service health should be verified in the application.')],
     sources=['scripts/build_user_guide_inventory.py','docs/user-guide/source_inventory.json'])
