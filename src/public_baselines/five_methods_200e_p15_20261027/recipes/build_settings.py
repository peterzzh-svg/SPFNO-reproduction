"""Document source settings separately from adaptations to our fixed clean-data protocol."""
from pathlib import Path
import hashlib,json,csv
R=Path(__file__).resolve().parent;M=R.parent/'four_dataset_methods_20261026';P=M/'repos'
def evidence(path,terms):
    p=M/path;lines=p.read_text(encoding='utf-8').splitlines()
    return {'file':path,'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),
            'line_matches':[{ 'line':i+1,'text':line.strip()[:220]} for i,line in enumerate(lines) if any(t.lower() in line.lower() for t in terms)][:35]}
E={
 'RF':evidence('repos/NINFA-UFES__ESPset/configs/paper_experiments.yaml',['n_estimators','max_features','scaler','n_splits']),
 'MetricEnsemble':evidence('repos/NINFA-UFES__ensemble-metric-learning/metric_loss_experiment.py',['normalize','RandomForestClassifier(500','max_epochs','batch_size','BalancedDataLoader','n = 15']),
 'MetricPaper':evidence('text/MetricEnsemble_2022.txt',['125','25 for','1000 decision','300 epochs','0.05','ensemble size']),
 'InceptionTime':evidence('repos/hfawaz__InceptionTime/classifiers/inception.py',['batch_size=64','nb_epochs=1500','nb_filters=32','monitor=']),
 'InceptionPaper':evidence('text/InceptionTime_2020.txt',['z-normalized']),
 'HydraMR':evidence('repos/angus924__hydra/code/hydra.py',['k = 8','g = 64','torch.diff','SparseScaler','sqrt','epsilon']),
 'MultiRocket':evidence('repos/ChangWeiTan/MultiRocket/multirocket/multirocket.py'.replace('ChangWeiTan/MultiRocket','ChangWeiTan__MultiRocket'),['num_features=','classifier=','StandardScaler','RidgeClassifierCV','np.logspace']),
 'CranfieldBaselines':evidence('repos/BlueAsuka__RAVEN/baseline.py',['smoothing','current','get_ts_dls','tfms =','fit_one_cycle']),
 'RAVEN':evidence('repos/BlueAsuka__RAVEN/raven.py',['minmax','np.trapz','cwt','uniform','LDA']),
 'CranfieldConfig':evidence('repos/BlueAsuka__RAVEN/config/config.json',['MA_WINDOW','SMOOTHING','EPOCHS','N_KERNELS','WAVELET','BOUND']),
 'PEECOM':evidence('repos/PEECOM_zenodo_22094342/extracted/src/src/loader/handlers.py',['_extract_features_from_sensors','_add_physics_domain_features','_apply_sensor_corrections','PS4','enabled']),
 'PEECOM_RF':evidence('repos/PEECOM_zenodo_22094342/extracted/scripts/scripts/run_lobo_experiment.py',['RF_PARAMS','K_FEATURES','StandardScaler','SelectKBest']),
 'PEECOMRelease':evidence('repos/PEECOM_zenodo_22094342/CONSOLIDATED_SUPPLEMENTARY_A-I.md',['1e-6','preprocess_efficient','SMOTE','alpha']),
 'PEECOM_Dummy':evidence('repos/PEECOM_zenodo_22094342/extracted/src/src/loader/peecom_preprocessor.py',['dummy','placeholder','np.random']),
 'CatBoost':evidence('repos/PEECOM_zenodo_22094342/extracted/scripts/scripts/compare_catboost_baseline.py',['iterations=','learning_rate=','depth=','l2_leaf','class_weight','stable_flag']),
 'CNNPaper':evidence('text/CNN_Koenig_Helmi_Sensors2020.txt',['1000 values','six consecutive','normalized','70% training','mini-batch sizes']),
 'GCAEC':evidence('repos/GCAEC_Gitlab_code/notebooks/zema_dataset/GCAEC_zema_pump_class.ipynb',['channels_means','train_test_split_ratio','active_channels','reshape','InstanceNormalization','loss_weights','args.epochs']),
 'CNNKH':evidence('repos/GCAEC_Gitlab_code/notebooks/zema_dataset/CNN_zema_pump_class.ipynb',['channels_means','train_test_split_ratio','reshape','args.epochs','SGD','batch_size']),
 'ZeMA_ETL':evidence('repos/GCAEC_Gitlab_code/data/condition_monitoring_of_hydraulic_systems_data_set_at_ZeMA/ZEMA_ETL.ipynb',['timedelta_range','resample','ffill','record_']),
 'TS2Vec':evidence('repos/zhihanyue__ts2vec/ts2vec.py',['crop_l =','crop_offset =','max_train_length','output_dims=320','batch_size=16']),
 'TS2VecMask':evidence('repos/zhihanyue__ts2vec/models/encoder.py',['p=0.5','mask_mode=','self.training']),
 'TRep':evidence('repos/let-it-care__t-rep/trep.py',['crop_l =','time_vec =','torch.arange','time_embedding','output_dims=128','batch_size=16']),
 'TRepREADME':evidence('repos/let-it-care__t-rep/README.md',['t2v_sin','n_epochs=80','PyTorch 2.0']),
 'MOMENT':evidence('repos/moment-timeseries-foundation-model__moment/momentfm/data/anomaly_detection_dataset.py',['UCR','self.seq_len','interpolate','downsampling']),
 'MOMENTMask':evidence('repos/moment-timeseries-foundation-model__moment/momentfm/utils/masking.py',['patch_len: int = 8','mask.sum']),
 'CHARMComparison':evidence('text/CHARM_2026.txt',['reconstruction head','1000','AdamW','99th percentile','frozen','MOMENT-1-large']),
 'ConvAE':evidence('repos/SKAB_official/core/Conv_AE.py',['_Random(0)','filters=1,','epochs=100','batch_size=32','validation_split=0.1']),
}
noaug={'explicit_input_augmentation':'none found in the selected training path; not a proof about every repository file',
       'reuse':'none','not_augmentation':['Dropout','BatchNorm/InstanceNorm','random initialization','random-kernel features']}
rows=[]
def add(ds,mid,original,adopt,aug,sources,changes,parameters=None,requires=None):
    rows.append({'dataset':ds,'model_id':mid,'original':original,'adopt':adopt,'augmentation':aug,
        'source_evidence':sources,'adaptations_and_conflicts':changes,'model_parameters':parameters or {},
        'required_before_training':requires or ['connect trainer to audited indices; verify actual model output/labels'],
        'source_training_code_runtime_verified':False,'input_helpers':'preprocessing.load_recipe_view or iter_recipe_windows'})

add('ESPset','RF',{'input':'7 handcrafted features; official code re-extracts them; its rms is RSS','split':'4-fold repeated CV in configuration'},
 {'input':'recomputed_rss_float64, 7D, clean5963 rows','preprocessing':'train-only feature StandardScaler to match paper; RF itself does not require it','class_count':5},
 noaug,['RF'],['default changed explicitly from audited standard-RMS helper to author-code RSS variant for this recipe; provided_public and standard-RMS remain separate input ablations',
 'replace original CV with mixed/strict11,22,33; use fixed validation, never new random nested sample folds'],
 {'n_estimators':1000,'max_features_grid':[2,3,4,5],'class_weight':None,'selection':'validation macro-F1'})
add('ESPset','MetricEnsemble',{'input':'6100 spectral bins; helper D.normalize(37.28941975) opaque in missing rpdbcs package',
 'paper':'balanced batches125=25/class; LeakyReLU.05; RF1000; max300epochs','repository':'PReLU,RF500,batch100,max100epochs; another script60'},
 {'input':'6100 clean spectral bins, train-q99 log1p common audited view','sampling':'training-only balanced real-sample batches125; replacement when needed','embedding':8,'class_count':5},
 {'reuse':'balanced sampling plus metric-loss pairs/triplets; no jitter/warping/SMOTE','scope':'train only; sampling is not synthetic augmentation'},
 ['MetricEnsemble','MetricPaper'],['opaque normalization replaced explicitly; cannot claim exact paper preprocessing','choose paper RF/activation/batch settings rather than conflicting code defaults','old5617/9-device split not reused'],
 {'ensemble_members':15,'loss_families':['ProxyAnchor','GeneralizedLiftedStructure','Contrastive'],'members_per_family':5,
  'n_estimators':1000,'max_features_grid':[1,2,3,4,5],'learning_rate_grid':[0.0001,0.001],'epochs_max':300,'batch_size':125,'embedding_dim':8,'activation':'LeakyReLU(.05)'},
 ['replace missing custom helper packages','implement explicit fixed validation and balanced sampler','patch activation; freeze chosen configuration before test'])
add('ESPset','InceptionTime',{'input':'UCR time series; paper per-series z-normalization','ensemble':'5 Inception networks'},
 {'input':'6100-bin order spectrum; per-spectrum z-score; no time-axis shift or warp','class_count':5},noaug,['InceptionTime','InceptionPaper'],
 ['transfer to a frequency/order axis; per-spectrum z-score can remove diagnostic amplitude and must be named','a single backbone is not the5-member InceptionTime ensemble'],
 {'ensemble_members':5,'depth':6,'filters':32,'kernel_sizes':[40,20,10],'batch_size':64,'epochs_max':1500})
for ds in ['ESPset','Cranfield']:
 add(ds,'HydraMR',{'input':'univariate UCR use; raw and first difference are algorithm branches','transform':'HYDRA competing kernels+MultiRocket pooling'},
  {'input':'audited train-q99 log1p6100 spectrum' if ds=='ESPset' else '400-point current cycles, author MA15, then train-only channel z-score',
   'feature_processing':'HYDRA SparseScaler; MultiRocket train-only feature StandardScaler; concatenate, then Ridge',
   'channel_budget':1},noaug,['HydraMR','MultiRocket'],
  ['input normalization for the new dataset is our declared transfer choice','do not use standalone MultiRocket logistic classifier and also claim a shared concatenated Ridge head','Ridge alpha selected on fixed validation, not samplewise internal CV that breaks groups'],
  {'hydra_groups':64,'hydra_kernels_per_group':8,'multirocket_requested_features':50000,'ridge_alpha_grid':'np.logspace(-3,3,10)'})
for mid in ['PEECOM','CatBoost']:
 add('ZeMA',mid,{'input':'published cached148D table with all17 variables; raw loader can correct sensor values','targets':'archive also predicts stable flag','original_split':'80/20 or cooler-block LOBO'},
  {'input':'published schema recomputed from native clean arrays: physical14=122D main; all17=148D separate author-budget reference',
   'targets':['cooler','valve','pump_leakage','accumulator'],'target_training':'independent classifier per target','stable_flag':'metadata only; retain all2205 cycles',
   'sensor_correction':False,'row_deletion':False,'SMOTE':False,
   'feature_processing':'train StandardScaler -> target-specific SelectKBest(f_classif,k=50)' if mid=='PEECOM' else 'raw derived features; train-only balanced class weights'},
  noaug,['PEECOM','PEECOM_Dummy','PEECOM_RF','PEECOMRelease'] if mid=='PEECOM' else ['PEECOM','CatBoost','PEECOMRelease'],
  ['never call placeholder process_all or load cached X_full.csv as our data','PS4/PS2/PS3/FS1/efficiency correction disabled','generic handler default142 differs from published148; main uses published8stats+12proxies, all2205 rows independently numerically checked',
   'SMOTE is a supplementary ablation, not required main pipeline','physical14 feature count differs from148; dimension determined from actual arithmetic'],
  {'n_estimators':200,'class_weight':'balanced','top_k':50} if mid=='PEECOM' else {'iterations':300,'learning_rate':0.05,'depth':6,'l2_leaf_reg':3.0,'class_weights':'training balanced'})
for mid in ['GCAEC','CNNKH']:
 add('ZeMA',mid,{'input':'17 variables resampled by ffill100Hz on inclusive0..60 grid; dropfirst; six-point mean to1000',
  'normalization':'raw values with model InstanceNormalization; external maximum scaling commented out' if mid=='GCAEC' else 'paper0..1 scaling; available reproduction divides by training channel maximum',
  'subset':'selected per-target subclass tables cover all levels; class IDs often reverse severity order'},
  {'input':'same author ETL1000-point view using physical14; all17 optional reference','target_training':'one separate model per component;3/4/3/4 classes','label_mapping':'our schema ascending level IDs, not old cid',
   'normalization':'none externally; retain internal InstanceNormalization' if mid=='GCAEC' else 'divide per-channel training maximum; reuse for val/test'},
  noaug,[mid,'ZeMA_ETL','CNNPaper'],['70/30 notebook and70/15/15 paper replaced by fixed24 protocols','do not treat dataset windows_per_epoch=1e6 variable as actual synthetic augmentation; generator yields finite full cycles',
   'GCAEC pump hardcodes Dense5; derive output size from actual3/4/3/4 labels','available CNN notebook is GCAEC authors reproduction, not original CNN author code','resampled view derived in memory; original native data unchanged'],
  {'batch_size':8,'epochs_max':1000,'learning_rate':0.001,'optimizer':'Adam','beta_1':0.9,'beta_2':0.98,'epsilon':1e-9,'loss_weights':{'reconstruction':1.0,'classification':1.0,'argmax_auxiliary':0.0}} if mid=='GCAEC' else {'batch_size':90,'epochs_max':50,'optimizer':'SGD','momentum':0.9,'learning_rate':0.001})
for mid in ['InceptionTime','LSTMFCN','RAVEN']:
 add('Cranfield',mid,{'input':'RAVEN comparison: current only;400 samples/cycle, MA15;13 severity states','split':'cycles randomly held out; paper30%,code20%'},
  {'input':'400-point current-only cycles; all5 inherit clean parent record','preprocessing':'author MA15, then sample minmax[-1,1]' if mid=='RAVEN' else 'author MA15, no extra external normalization in dataset-specific tsai path',
   'aggregation':'mean class probabilities over5 cycles per record; primary metrics at record level','class_count':13},
  noaug,['CranfieldBaselines','CranfieldConfig','RAVEN'] if mid=='RAVEN' else ['CranfieldBaselines','CranfieldConfig'],
  ['do not mix standalone UCR defaults with dataset-specific RAVEN/tsai settings','current-only primary is an explicit sensor-budget choice; error+current only as separately named equal-budget comparison','no original cycle-level random split'],
  {'random_scales':300,'scale_distribution':'uniform(.1,500)','wavelet':'morl','pooling':'integral via np.trapz','classifier':'LDA'} if mid=='RAVEN' else {'implementation':'tsai RAVEN comparison','epochs_max':300,'batch_size':64,'schedule':'fit_one_cycle','ensemble_members':1})
for mid in ['MOMENTLP','TS2Vec','TRep','ConvAE']:
 aug={'reuse':'none; frozen pretrained encoder and train linear reconstruction head','masking':'padding input_mask is not data augmentation'} if mid=='MOMENTLP' else (
  {'reuse':'overlapping random crops + timestamp binomial masking(p=.5)','scope':'normal training windows only; disable in validation/calibration/test','additional_noise_warp_mixup':False}
  if mid in ['TS2Vec','TRep'] else noaug)
 original={'task':'CHARM comparator uses each SKAB trial, separate training and linear reconstruction probe' if mid!='ConvAE' else 'official trial prefix400;60-observation windows; per-trial train StandardScaler',
  'checkpoint_or_encoder':'AutonLab/MOMENT-1-large embedding mode; frozen' if mid=='MOMENTLP' else 'self-supervised source encoder then freeze' if mid in ['TS2Vec','TRep'] else 'convolutional autoencoder'}
 params={'linear_head_optimizer':'AdamW','linear_head_learning_rate':0.001,'linear_head_weight_decay':0.0,'linear_head_epochs_max':1000} if mid!='ConvAE' else {'optimizer':'Adam','learning_rate':0.001,'batch_size':32,'epochs_max':100,'dropout':0.2,'kernel':7,'stride':2}
 if mid=='TRep':params.update(time_embedding='t2v_sin',time_embedding_dim=64,output_dim=128,pretraining_lr=0.001,pretraining_batch_size=16)
 if mid=='TS2Vec':params.update(output_dim=320,hidden_dim=64,depth=10,pretraining_lr=0.001,pretraining_batch_size=16)
 if mid=='MOMENTLP':params.update(context_tensor_length=512,patch_length=8,valid_observations=64)
 add('SKAB',mid,original,{'input':'8 physical channels; shared64 observed points, no interpolation, time_view=observation_index','normalization':'audited train-only per-channel StandardScaler',
  'training_source':'fixed7066 clean normal rows;1710 normal calibration rows; no anomaly representation pretraining',
  'context_policy':'shared64 is OUR adaptation: MOMENT partial-patch60 avoided; other methods also64 for equal context',
  'padding':'MOMENT left pad to512, valid64 represented by8 complete patches; mask448 padding' if mid=='MOMENTLP' else 'none',
  'threshold':'primary normal-calibration quantile.999 *4/3 of same scalar endpoint anomaly score; paper alternative.99 kept separate',
  'evaluation':'endpoint channel-mean absolute reconstruction residual; unique-unambiguous mask; no point adjustment; no official all-window-persistence smoothing'},
  aug,['MOMENT','MOMENTMask','CHARMComparison'] if mid=='MOMENTLP' else ['TS2Vec','TS2VecMask','CHARMComparison'] if mid=='TS2Vec' else ['TRep','TRepREADME','CHARMComparison'] if mid=='TRep' else ['ConvAE'],
  ['global independent normal training differs from trial-prefix paper training','64-point context is a documented adaptation; supplementary common60 comparison may exclude or modify MOMENT',
   'calibration threshold and causal endpoint score differ from official window-residual/persistence scoring',
   'TRep author time vector uses observation indices; real wall-clock Delta-t is not used automatically']+(['official last output filters1 cannot reconstruct8 independent channels; must change to8 and verify no broadcasting','official _Random(0) must accept11/22/33'] if mid=='ConvAE' else []),params,
  ['verify trained output N,time,8 with no broadcast','fit no validation/test normalizers','model integration not yet runtime verified']+
  (['download and pin checkpoint revision/hash','implement frozen embedding+new linear head; do not substitute zero-shot built-in reconstruction','verify padding mask through actual model'] if mid=='MOMENTLP' else ['provide explicit pretraining budget before scheduling'] if mid in ['TS2Vec','TRep'] else ['patch output channels andseed','normal-only early-stop subset must be formed from training rows before windows']))

assert len(rows)==16 and len({(x['dataset'],x['model_id']) for x in rows})==16
common={'version':'method_reuse_v1_20261026','datasets':['ESPset','ZeMA','Cranfield','SKAB'],'seeds':[11,22,33],'protocols':['mixed','strict'],
 'data_protocol':'audited v2 data_lock required; do not run original dataset splitters','no_sensor_array_or_index_changes':True,
 'fit_scope':'training only; do not refit feature scaling/selectors on validation, calibration or test',
 'same_sensor_budget_within_dataset':True,'no_synthetic_fault_examples_in_main':True,
 'all_models_share_indices_but_not_forced_to_share_author_specific_normalization':True,
 'no_training_launched':True,'runtime_status':'input arithmetic checked;16 end-to-end model trainers NOT verified',
 'source_priority':'dataset-specific runnable path for input arithmetic; explicit paper-over-code selection only where recorded; unresolved settings never called exact reproduction'}
(R/'configs').mkdir(exist_ok=True)
for row in rows:(R/'configs'/f"{row['dataset']}_{row['model_id']}.json").write_text(json.dumps({'common':common,**row},ensure_ascii=False,indent=2),encoding='utf-8')
(R/'SETTINGS_CATALOG.json').write_text(json.dumps({'common':common,'methods':rows},ensure_ascii=False,indent=2),encoding='utf-8')
(R/'SOURCE_EVIDENCE.json').write_text(json.dumps(E,ensure_ascii=False,indent=2),encoding='utf-8')
with (R/'SETTINGS_SUMMARY.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=['dataset','model_id','input','augmentation','adaptations','source_evidence']);w.writeheader()
    for x in rows:w.writerow({'dataset':x['dataset'],'model_id':x['model_id'],'input':x['adopt'].get('input'),
      'augmentation':json.dumps(x['augmentation'],ensure_ascii=False),'adaptations':' | '.join(x['adaptations_and_conflicts']),'source_evidence':','.join(x['source_evidence'])})
print('16 SOURCE-ATTRIBUTED REUSE SETTINGS WRITTEN')
