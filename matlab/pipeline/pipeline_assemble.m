function pipeline_assemble(outdir,provenance,revision,ids,cohort)
% Assemble the participant files of one configuration into FC.mat (primary cohort) and, when the cohort contains
% participants marked primary = 0, FC_all_passing.mat (everyone who passed quality control). Every file is checked
% against the configuration; participants failing the block, node, window or regression rules are excluded and
% listed in assembly_manifest.mat; blocks_qc.csv records the quality measures of every block.
pdir=fullfile(outdir,'participants'); records={}; excluded={}; missing={}; rows={};
for k=1:numel(ids)
    id=char(ids(k)); f=fullfile(pdir,[id '.mat']);
    if ~isfile(f)
        reason='missing participant output'; failure=fullfile(pdir,[id '.failure.mat']);
        if isfile(failure), x=load(failure); reason=x.failure.message; end
        missing(end+1,:)={id,reason}; continue;
    end
    m=load(f); assert(isfield(m.info,'provenance') && isequaln(m.info.provenance,provenance), ...
        'pipeline:ConfigurationMismatch','Configuration mismatch in %s; use a new PIPELINE_CONFIG or PIPELINE_FORCE=1',f);
    Q=m.Q; names={Q.condition}; expected={'RS0','Sham','2Hz','10Hz','25Hz','40Hz','RS1'};
    pass=numel(names)==7 && numel(unique(names))==7 && all(ismember(expected,names)); reasons={};
    if ~pass, reasons{end+1}='incomplete/duplicate conditions'; end
    checks={'block_pass','node_pass','window_pass','regression_ok'};
    for i=1:numel(checks)
        if ~all([Q.(checks{i})]), pass=false; reasons{end+1}=checks{i}; end
    end
    if strcmp(provenance.rules.ss_fallback,'exclude') && ~all([Q.ss_ok]), pass=false; reasons{end+1}='no good short channel'; end
    if ~all(isfinite(m.FC(:))), pass=false; reasons{end+1}='nonfinite primary connectivity'; end
    ix=find(cohort.ID==string(id)); assert(numel(ix)==1); primary=cohort.primary(ix)==1;
    for ci=1:numel(Q)
        q=Q(ci); rows(end+1,:)={id,m.info.group,q.condition,q.good_long,q.good_short,q.kept_seconds,q.kept_minutes, ...
            q.node_nchan(1),q.node_nchan(2),q.node_nchan(3),q.node_nchan(4), ...
            q.ctrl_good(1),q.ctrl_good(2),q.ctrl_good(3),q.ctrl_good(4),q.ncomp_ss,q.block_pass,q.node_pass, ...
            q.window_pass,q.ss_ok,q.regression_kind,q.regression_ok,pass,primary,q.Fs,q.kept_samples};
    end
    if pass, records{end+1}=struct('m',m,'primary',primary);
    else, excluded(end+1,:)={id,m.info.group,strjoin(reasons,'; ')}; end
end
names={'ID','group','condition','good_long','good_short','kept_seconds','kept_minutes','n_mPFC','n_IPL','n_dPPC','n_LTC', ...
    'ctrl_FT9F9_good','ctrl_FT10F10_good','ctrl_P9_good','ctrl_P10_good','ncomp_ss','block_pass','node_pass','window_pass', ...
    'ss_ok','regression_kind','regression_ok','participant_retained','primary_cohort','Fs','kept_samples'};
if ~isempty(rows), writetable(cell2table(rows,'VariableNames',names),fullfile(outdir,'blocks_qc.csv')); end
manifest=struct('missing',{missing},'excluded',{excluded},'provenance',provenance,'expected_ids',{cellstr(ids)});
save(fullfile(outdir,'assembly_manifest.mat'),'-struct','manifest','-v7');
assert(isempty(missing),'pipeline:MissingParticipants','Assembly incomplete; see assembly_manifest.mat');
passed=string(cellfun(@(r) r.m.info.ID,records,'UniformOutput',false));
absent=cohort.ID(cohort.primary==1 & ~ismember(cohort.ID,passed));
assert(isempty(absent),'pipeline:PrimaryCohortChanged','Primary participants fail quality control: %s',strjoin(cellstr(absent),','));
write_result(records,true,outdir,'FC.mat',provenance,revision,excluded,missing);
if any(cellfun(@(r) ~r.primary,records)), write_result(records,false,outdir,'FC_all_passing.mat',provenance,revision,excluded,missing); end
end

function write_result(records,primary_only,outdir,filename,provenance,revision,excluded,missing)
labels={'mPFC','IPL','dPPC','LTC'}; all_labels=[labels {'ctrlL_FT9F9','ctrlR_FT10F10','ctrlL_P9','ctrlR_P10'}];
out=struct('node_labels',{labels},'all_node_labels',{all_labels},'condition_names',{{'RS0','Sham','2 Hz','10 Hz','25 Hz','40 Hz','RS1'}}, ...
    'rules',provenance.rules,'provenance',provenance,'git_revision',revision,'excluded',{excluded},'missing',{missing}, ...
    'primary_only',primary_only,'created_on',datestr(now),'source','run_pipeline.m');
fields={'FC','FC_pre','FC_ctrl','FC_pre_ctrl'};
for gg={'HC','MDD'}
    g=gg{1}; ids={}; values=cell(1,numel(fields));
    for k=1:numel(records)
        rec=records{k}; if ~strcmp(rec.m.info.group,g) || (primary_only && ~rec.primary), continue; end
        ids{end+1}=rec.m.info.ID;
        for f=1:numel(fields), a=rec.m.(fields{f}); values{f}(end+1,:,:,:)=a; end
    end
    assert(~isempty(ids),'No retained %s participants',g); out.(['Desired_subjects_' g])=ids;
    for f=1:numel(fields), out.([fields{f} '_' g '_all'])=values{f}; end
    fprintf('%s %s: %d participants\n',filename,g,numel(ids));
end
temp=[tempname(outdir) '.mat']; save(temp,'-struct','out','-v7'); movefile(temp,fullfile(outdir,filename),'f');
end
