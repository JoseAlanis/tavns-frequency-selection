% run_pipeline.m -- preprocessing and four-node DMN connectivity of one configuration, participant by participant.
%
% Reads the NIRx exports of every participant of the cohort, cuts the seven analysis blocks from the timing table,
% runs quality control (QT-NIRS), motion correction (TDDR, wavelet), the modified Beer-Lambert law, the nuisance
% regression against the short-separation and extracerebral channels, forms the four DMN node time courses from the
% forward-model channel weights and computes their robust correlation per block. One .mat file per participant is
% written to results/pipeline/<config>/participants/; a separate assembly step (PIPELINE_ASSEMBLE_ONLY=1, same
% configuration) checks every participant file against the configuration and writes FC.mat and blocks_qc.csv.
%
% Configuration through environment variables:
%   PIPELINE_CONFIG            name of the configuration (output folder; required)
%   PIPELINE_COHORT            CSV with ID, group, primary (default inputs/cohort.csv); IDs outside it are not processed
%   PIPELINE_IDS, PIPELINE_GROUP  restrict the run to some IDs (comma-separated) or one group (HC | MDD)
%   PIPELINE_CHROMOPHORE       hbo | hbr | hbt (hbt = HbO + HbR formed before the regression; default hbo)
%   PIPELINE_WAVELET_SCALING   remove | keep the coarsest wavelet scaling coefficients (default remove)
%   PIPELINE_HIGHPASS          cutoff in Hz of a zero-phase 3rd-order Butterworth high-pass applied before the
%                              regression (default none; not combinable with PIPELINE_BANDPASS)
%   PIPELINE_BANDPASS          lo,hi in Hz of a zero-phase 3rd-order Butterworth band-pass before the regression
%   PIPELINE_GLOBAL_REG        1 adds the two extracerebral channels (FT9-F9, FT10-F10) to the regressors (default 0)
%   PIPELINE_SS_FALLBACK       exclude | skip | extracerebral: what to do when a block has no good short channel
%   PIPELINE_BLOCK_LONG_FRAC   block rule: fraction of the 89 long channels that must be good (default 0.7)
%   PIPELINE_SCRUB             0 keeps every sample instead of scrubbing windows (default 1)
%   PIPELINE_SAVE_CHANNELS     1 also stores the residualised channel data and spectra per block (default 0)
%   PIPELINE_FORCE             1 overwrites participant files that were produced with a different configuration
%   PIPELINE_ASSEMBLE_ONLY     1 runs only the assembly of an existing set of participant files
%
% Outputs per participant: FC (7 x 4 x 4 robust correlations of the four nodes), FC_pre (before the regression),
% FC_ctrl / FC_pre_ctrl (pairwise correlations including the four control channels), FC_allcols / FC_pre_allcols
% (joint estimate over all available columns), TS (7 x samples x 8 node and control time courses), Q (per-block
% quality record), nodeW (97 x 4 channel weights), pairs97, channels (optional channel export), info (configuration).
%
% Needs the NIRS Brain AnalyzIR toolbox, QT-NIRS and the modified toolbox functions on the MATLAB path; the modified
% functions are not included (see matlab/toolbox_placeholders/README.md).
% Run from the repository root, e.g.  PIPELINE_CONFIG=primary PIPELINE_GLOBAL_REG=1 PIPELINE_SS_FALLBACK=extracerebral \
%   matlab -batch "run('matlab/pipeline/run_pipeline.m')"      (or through analysis/run_variants.py)
P=fileparts(fileparts(fileparts(mfilename('fullpath'))));
addpath(fullfile(P,'matlab/pipeline'));
TAG=getenv('PIPELINE_CONFIG'); assert(~isempty(TAG),'Set PIPELINE_CONFIG to the name of the configuration');
outdir=fullfile(P,'results/pipeline',TAG); pdir=fullfile(outdir,'participants'); if ~isfolder(pdir), mkdir(pdir); end
IDS=strtrim(split(getenv('PIPELINE_IDS'),',')); IDS=IDS(strlength(IDS)>0);
GROUP=getenv('PIPELINE_GROUP'); SSFB=getenv('PIPELINE_SS_FALLBACK'); if isempty(SSFB), SSFB='exclude'; end
assert(ismember(SSFB,{'exclude','skip','extracerebral'}),'Invalid short-channel fallback');
SCRUB=~strcmp(getenv('PIPELINE_SCRUB'),'0'); FORCE=strcmp(getenv('PIPELINE_FORCE'),'1');
ASSEMBLE_ONLY=strcmp(getenv('PIPELINE_ASSEMBLE_ONLY'),'1'); SAVE_CHANNELS=strcmp(getenv('PIPELINE_SAVE_CHANNELS'),'1');
SCALING=getenv('PIPELINE_WAVELET_SCALING'); if isempty(SCALING), SCALING='remove'; end
assert(ismember(SCALING,{'remove','keep'}),'Invalid wavelet scaling mode');
bptxt=getenv('PIPELINE_BANDPASS'); BP=[];
if ~isempty(bptxt), BP=str2double(split(bptxt,','))'; assert(numel(BP)==2 && all(isfinite(BP)) && BP(1)>0 && BP(2)>BP(1),'Invalid band-pass'); end
GLOBAL_REG=strcmp(getenv('PIPELINE_GLOBAL_REG'),'1');
CHROM=getenv('PIPELINE_CHROMOPHORE'); if isempty(CHROM), CHROM='hbo'; end
bftxt=strtrim(getenv('PIPELINE_BLOCK_LONG_FRAC')); BLOCK_FRAC=.7;
if ~isempty(bftxt)
    assert(~isempty(regexp(bftxt,'^\d*\.?\d+$','once')),'Invalid block fraction text: %s',bftxt);
    BLOCK_FRAC=str2double(bftxt); assert(isscalar(BLOCK_FRAC) && BLOCK_FRAC>0 && BLOCK_FRAC<=1,'Invalid block fraction');
end
assert(ismember(CHROM,{'hbo','hbr','hbt'}),'Invalid chromophore');
hptxt=strtrim(getenv('PIPELINE_HIGHPASS')); HP=[];
if ~isempty(hptxt)                                                                 % only an empty setting means none
    assert(~isempty(regexp(hptxt,'^\d*\.?\d+([eE][-+]?\d+)?$','once')),'Invalid high-pass text: %s',hptxt);
    HP=str2double(hptxt); assert(isscalar(HP) && isfinite(HP) && HP>0,'Invalid high-pass cutoff');
    assert(isempty(BP),'Band-pass and high-pass cannot be combined');
end
% Processing rules. Quality control: SCI >= 0.7 and PSP >= 0.1 in >= 60 % of the 3-s windows (cardiac band 0.5-2.33 Hz);
% a block needs BLOCK_FRAC of the 89 long channels, every node >= 2 channels, >= 210 s of retained data after scrubbing
% windows in which fewer than 70 % of the retained long channels are good. Channel weights below 1 % are dropped; the
% nuisance PCA keeps the components explaining 90 % of the variance; partial pathlength factor 0.1 (both wavelengths).
R=struct('sci',.7,'psp',.1,'win_frac',.6,'fcut',[.5 2.33],'window_s',3, ...
    'block_long_frac',BLOCK_FRAC,'n_long',89,'node_min_ch',2,'scrub_long_frac',.7, ...
    'min_seconds',210,'target_seconds',240,'duration_rule','retained_samples/Fs', ...
    'weight_floor',.01,'pca_var',.9,'ppf',.1,'tddr_split',true,'wavelet_sthresh',4, ...
    'wavelet_basis','sym8','wavelet_scaling',SCALING,'ss_fallback',SSFB,'scrub',SCRUB, ...
    'exclusive_nodes',true,'bandpass',BP,'global_reg',GLOBAL_REG,'save_channels',SAVE_CHANNELS, ...
    'chromophore',CHROM,'highpass',HP,'highpass_design','butter(3,fc/(Fs/2),''high'') + filtfilt');
% Node parcels (Schaefer 2018, 7-network labels) and the four control channels: two over the temporal muscles that
% enter the regression when PIPELINE_GLOBAL_REG=1 (FT9-F9, FT10-F10) and two held out as extracerebral controls (P9, P10).
NODES={'mPFC','^Default[ABC]_PFCm';'IPL','^Default[ABC]_IPL';'dPPC','^DorsAttnA_SPL|^ContC_pCun';'LTC','^Default[ABC]_Temp'};
CTRL={'S11_D11','S19_D19','S15_D15','S23_D23'}; CTRL_REG=[true true false false];
node_labels=[NODES(:,1)',{'ctrlL_FT9F9','ctrlR_FT10F10','ctrlL_P9','ctrlR_P10'}];
wfile=fullfile(P,'inputs/channel_parcel_weights.csv');
tfile=fullfile(P,'inputs/condition_timing.csv');
provenance=pipeline_provenance(P,R,wfile,tfile);
W=readtable(wfile,'TextType','string'); tok=regexp(W.channel,'^S(\d+)D(\d+)$','tokens','once');
W.source=cellfun(@(t) str2double(t{1}),tok); W.detector=cellfun(@(t) str2double(t{2}),tok);
nodeW=zeros(97,size(NODES,1)); pairs97=[];
node_weight=@(pairs,k) arrayfun(@(i) sum(W.weight(W.source==pairs(i,1) & W.detector==pairs(i,2) & ~cellfun(@isempty,regexp(W.parcel,NODES{k,2},'once')))),(1:size(pairs,1))');
T=readtable(tfile,'TextType','string'); T=T(~isnan(T.onset_s) & T.eligible,:);
ids=unique(T.ID,'stable');
cfile=getenv('PIPELINE_COHORT'); if isempty(cfile), cfile=fullfile(P,'inputs/cohort.csv'); end
cohort=readtable(cfile,'TextType','string'); assert(numel(unique(cohort.ID))==height(cohort),'Duplicate cohort IDs');
assert(all(ismember(cohort.ID,ids)),'Cohort IDs absent from the timing table'); ids=cohort.ID;
if ~isempty(GROUP), ids=ids(arrayfun(@(i) T.group(find(T.ID==i,1))==string(GROUP),ids)); end
if ~isempty(IDS), ids=ids(ismember(ids,string(IDS))); end
CONDS={'RS0','Sham','2Hz','10Hz','25Hz','40Hz','RS1'};
if ASSEMBLE_ONLY
    assert(isempty(GROUP) && isempty(IDS),'Assembly requires the whole cohort');
    pipeline_assemble(P,outdir,provenance,ids,cohort); return;
end
fprintf('Pipeline: %d participants, configuration %s, chromophore %s, wavelet scaling %s, BP %s, HP %s\n',numel(ids),TAG,CHROM,SCALING,mat2str(BP),mat2str(HP));
for i=1:numel(ids)
    id=ids(i); f_out=fullfile(pdir,sprintf('%s.mat',id));
    if isfile(f_out) && ~FORCE
        cached=load(f_out,'info');
        assert(isfield(cached.info,'provenance') && isequaln(cached.info.provenance,provenance), ...
            'pipeline:ConfigurationMismatch','Configuration mismatch for %s; use a new PIPELINE_CONFIG or PIPELINE_FORCE=1',id);
        fprintf('%s cached with matching configuration\n',id); continue;
    end
    rows=T(T.ID==id,:); grp=rows.group(1); t0=tic;
    try
        folder=fullfile(P,'data/raw',char(grp+"s"),char(id)); raw=nirs.io.loadNIRx(folder,false);
        raw=nirs.modules.LabelShortSeperation().run(raw);
        lk=raw.probe.link; is760=lk.type==min(lk.type); pairsL=[lk.source(is760) lk.detector(is760)]; isShort=logical(lk.ShortSeperation(is760));
        assert(size(pairsL,1)==97,'Unexpected channel count');
        if isempty(pairs97)
            pairs97=pairsL; for k=1:size(NODES,1), nodeW(:,k)=node_weight(pairs97,k); end
            [wmax,kmax]=max(nodeW,[],2); nodeW=zeros(size(nodeW)); nodeW(sub2ind(size(nodeW),(1:97)',kmax))=wmax;
        end
        assert(isequal(pairsL,pairs97),'Probe order differs');
        ctrl_idx=zeros(1,numel(CTRL));
        for c=1:numel(CTRL), sd=sscanf(CTRL{c},'S%d_D%d'); ctrl_idx(c)=find(pairsL(:,1)==sd(1) & pairsL(:,2)==sd(2)); end
        nN=numel(node_labels); FC=NaN(7,4,4); FC_pre=FC; FC_ctrl=NaN(7,nN,nN); FC_pre_ctrl=FC_ctrl;
        FC_allcols=FC_ctrl; FC_pre_allcols=FC_ctrl; TS=NaN(7,1900,nN); Q=struct([]); channels=cell(1,7);
    for r = 1:height(rows)
        cond = char(rows.condition(r)); ci = find(strcmp(CONDS, cond)); assert(numel(ci)==1); on = rows.onset_s(r); en = rows.end_s(r);
        keep = raw.time >= on & raw.time < en; assert(nnz(keep)>20,'Empty/short block'); blk = raw; blk.data = raw.data(keep, :); blk.time = raw.time(keep) - raw.time(find(keep, 1));
        % ---- quality control (QT-NIRS arrays)
        job = nirs.modules.QT(); job.fCut = R.fcut; job.windowSec = R.window_s; job.qThreshold = R.win_frac; job.sciThreshold = R.sci; job.pspThreshold = R.psp; job.guiFlag = 0;
        qc = job.run(blk); q = qc.qMats; ML = q.MeasList; pq = ML(ML(:, 4) == min(ML(:, 4)), 1:2);
        goodwin = (q.sci_array >= R.sci) & (q.power_array >= R.psp);                    % QT channel order x windows
        [tf, loc] = ismember(pairsL, pq, 'rows'); assert(all(tf)); goodwin = goodwin(loc, :);   % -> probe order
        chgood = mean(goodwin, 2) >= R.win_frac;
        good_long = nnz(chgood & ~isShort); good_short = nnz(chgood & isShort);
        usable = mean(goodwin(chgood & ~isShort, :), 1) >= R.scrub_long_frac;          % windows
        spw = q.sampPerWindow; nS = size(blk.data, 1); smask = false(nS, 1);
        for w = find(usable), smask((w - 1) * spw + 1 : min(w * spw, nS)) = true; end
        if ~R.scrub, smask(:) = true; smask(min(numel(usable) * spw, nS) + 1 : end) = false; end
        Fs=blk.Fs; kept_samples=nnz(smask); kept_seconds=kept_samples/Fs;
        kept_windows=nnz(usable); if ~R.scrub, kept_windows=numel(usable); end
        % ---- preprocessing (all channels)
        od = nirs.modules.OpticalDensity().run(blk);
        spectrum=struct(); if SAVE_CHANNELS, spectrum.(['raw_' CHROM])=hb_spectrum(od,pairsL,R.ppf,CHROM); end
        tddr = nirs.modules.TDDR(); tddr.split_PosNeg = R.tddr_split; od = tddr.run(od);
        if SAVE_CHANNELS, spectrum.(['tddr_' CHROM])=hb_spectrum(od,pairsL,R.ppf,CHROM); end
        wf = nirs.modules.WaveletFilter(); wf.sthresh = R.wavelet_sthresh; wf.wbasis = R.wavelet_basis; wf.removeScaling = strcmp(R.wavelet_scaling,'remove'); od = wf.run(od);
        mb = nirs.modules.BeerLambertLaw(); mb.PPF = R.ppf; hb = mb.run(od);
        hb = nirs.modules.LabelShortSeperation().run(hb); hb1 = select_type(hb, CHROM);        % one chromophore from here on
        lh = hb1.probe.link; [tf, loc] = ismember(pairsL, [lh.source lh.detector], 'rows'); assert(all(tf)); X0 = hb1.data(:, loc);   % probe order
        if SAVE_CHANNELS, spectrum.(['wavelet_' CHROM])=power_spectrum(X0,Fs); end
        if ~isempty(BP)                                                                    % zero-phase Butterworth band-pass on every finite channel
            [bb, ab] = butter(3, BP / (Fs / 2), 'bandpass'); ok = all(isfinite(X0), 1);
            X0(:, ok) = filtfilt(bb, ab, X0(:, ok));
        end
        if ~isempty(HP)                                                                    % zero-phase Butterworth high-pass (alternative drift removal)
            assert(HP < Fs / 2, 'High-pass cutoff at or above Nyquist');
            [bh, ah] = butter(3, HP / (Fs / 2), 'high'); ok = all(isfinite(X0), 1);
            X0(:, ok) = filtfilt(bh, ah, X0(:, ok));
        end
        % ---- nuisance regression: the regressor set is built here; the toolbox's own long-channel fallback is never used
        ss_ok=good_short>=1; ncomp=0; X=X0; X(:,~chgood)=NaN;
        reg=chgood & isShort; extra=false(97,1); extra(ctrl_idx(CTRL_REG))=chgood(ctrl_idx(CTRL_REG));
        regression_kind='short'; regression_ok=true;
        if ss_ok
            if GLOBAL_REG, reg=reg | extra; regression_kind='short+extracerebral'; end
        elseif strcmp(SSFB,'extracerebral')
            reg=extra; regression_kind='extracerebral_fallback'; regression_ok=any(reg);
        elseif strcmp(SSFB,'skip')
            reg(:)=false; regression_kind='unregressed_skip';
        else
            reg(:)=false; regression_kind='excluded_no_short'; regression_ok=false;
        end
        if any(reg)
            sel=chgood; d=hb1; d.data=X0(:,sel); d.probe.link=lh(loc(sel),:);
            d.probe.link.ShortSeperation=reg(sel);
            filt=advanced.nirs.modules.ShortDistanceFilter_SA(); filt.splittypes=0; d=filt.run(d);   % PCA of the regressors (90 % variance) + AR-IRLS; see THIRD_PARTY.md
            X(:,sel)=d.data; ncomp=sscanf(d.description,'%d components');
        end
        if SAVE_CHANNELS
            spectrum.(['filtered_' CHROM])=power_spectrum(X0,Fs); spectrum.(['regressed_' CHROM])=power_spectrum(X,Fs);
            pre=X0; pre(:,~chgood)=NaN;
            channels{ci}=struct('XC_pre',single(pre'),'XC_post',single(X'), ...
                'smask',smask,'winmask',goodwin','chgood',chgood,'Fs',Fs,'onset',on, ...
                'condition',cond,'chromophore',CHROM,'regressors',reg,'spectra',spectrum);   % regressor channels are not residualised: XC_pre == XC_post there
        end
        % ---- node and control signals
        ts = NaN(nS, nN); ts_pre = NaN(nS, nN); nch = zeros(1, size(NODES, 1));
        for k = 1:size(NODES, 1)
            sel = chgood & ~isShort & nodeW(:, k) >= R.weight_floor; nch(k) = nnz(sel);
            if nch(k) >= 1, w = nodeW(sel, k) / sum(nodeW(sel, k)); ts(:, k) = X(:, sel) * w; ts_pre(:, k) = X0(:, sel) * w; end
        end
        cg = chgood(ctrl_idx);
        for c = 1:numel(CTRL)
            if cg(c), ts(:, 4 + c) = X(:, ctrl_idx(c)); ts_pre(:, 4 + c) = X0(:, ctrl_idx(c)); end
            if cg(c) && GLOBAL_REG && CTRL_REG(c), ts(:, 4 + c) = X0(:, ctrl_idx(c)); end     % a regressor is not itself regressed
        end
        ts(~smask, :) = NaN; ts_pre(~smask, :) = NaN;
        [brain,ctrl,allcols]=pipeline_fc_matrices(ts);
        FC(ci,:,:)=brain; FC_ctrl(ci,:,:)=ctrl; FC_allcols(ci,:,:)=allcols;
        [brain,ctrl,allcols]=pipeline_fc_matrices(ts_pre);
        FC_pre(ci,:,:)=brain; FC_pre_ctrl(ci,:,:)=ctrl; FC_pre_allcols(ci,:,:)=allcols;
        TS(ci, 1:nS, :) = ts;
        qrow=struct('condition',cond,'good_long',good_long,'good_short',good_short, ...
            'kept_windows',kept_windows,'n_windows',numel(usable),'kept_seconds',kept_seconds, ...
            'kept_minutes',kept_seconds/60,'kept_samples',kept_samples,'Fs',Fs, ...
            'node_nchan',nch,'ctrl_good',cg','ncomp_ss',ncomp, ...
            'block_pass',good_long>=ceil(R.block_long_frac*R.n_long),'node_pass',all(nch>=R.node_min_ch), ...
            'window_pass',kept_seconds>=R.min_seconds,'ss_ok',ss_ok,'regression_kind',regression_kind, ...
            'regression_ok',regression_ok,'n_samples',nS);
        if isempty(Q), Q=qrow; else, Q(end+1)=qrow; end
        fprintf('   %s %-5s long %2d short %d kept %.2f s nodes %s regression %s\n',id,cond,good_long,good_short,kept_seconds,mat2str(nch),regression_kind);
    end
        info=struct('ID',char(id),'group',char(grp),'node_labels',{node_labels},'conditions',{CONDS}, ...
            'rules',R,'nodes',{NODES},'provenance',provenance,'created',datestr(now));
        temp=[tempname(pdir) '.mat'];
        save(temp,'FC','FC_pre','FC_ctrl','FC_pre_ctrl','FC_allcols','FC_pre_allcols','TS','Q','info','nodeW','pairs97','channels','-v7');
        movefile(temp,f_out,'f');
        fprintf('[%s] %s done in %.0f s\n',datestr(now,'HH:MM:SS'),id,toc(t0));
    catch e
        failure=struct('ID',char(id),'message',e.message,'report',getReport(e),'provenance',provenance);
        save(fullfile(pdir,sprintf('%s.failure.mat',id)),'failure','-v7');
        fprintf(2,'%s FAILED: %s\n',id,e.message); rethrow(e);
    end
end
fprintf('Worker complete; run the assembly step (PIPELINE_ASSEMBLE_ONLY=1) after all workers finish.\n');

function out=select_type(hb,chrom)
% Keep one chromophore; hbt = HbO + HbR computed by the toolbox before any regression.
if strcmp(chrom,'hbt'), hb=nirs.modules.CalculateTotalHb().run(hb); end
kt=nirs.modules.KeepTypes(); kt.types=chrom; out=kt.run(hb);
assert(height(out.probe.link)==97 && all(strcmpi(out.probe.link.type,chrom)),'Chromophore selection failed for %s',chrom);
end

function s=hb_spectrum(od,pairs,ppf,chrom)
mb=nirs.modules.BeerLambertLaw(); mb.PPF=ppf; hb=mb.run(od);
hb=select_type(hb,chrom);
[tf,loc]=ismember(pairs,[hb.probe.link.source hb.probe.link.detector],'rows'); assert(all(tf));
s=power_spectrum(hb.data(:,loc),hb.Fs);
end

function s=power_spectrum(x,fs)
win=min(512,size(x,1)); good=all(isfinite(x),1); ps=NaN(floor(win/2)+1,size(x,2));
[p,f]=pwelch(x(:,good),hamming(win),floor(win/2),win,fs); ps(:,good)=p;
s=struct('frequency',f,'power',single(ps));
end
