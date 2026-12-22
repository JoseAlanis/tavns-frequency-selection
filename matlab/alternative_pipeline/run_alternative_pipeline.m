% run_alternative_pipeline.m -- the alternative processing pipeline of the sensitivity analysis (atlas-based channel
% weights, SCI >= 0.8, nuisance regression on the region time series), from the raw NIRx exports to the four-node DMN
% connectivity matrices of every block, for both groups in one run.
%
% The processing steps were written by Sarah Alizadeh. The two groups are processed in sequence.
% Participants come from
% inputs/cohort_alternative_pipeline.csv (this pipeline has its own cohort); the channel-to-region weights for the AAL
% atlas from inputs/aal_channel_weights.csv (source, detector, weight, Name), which is not included because it derives
% from the fOLD toolbox (see inputs/README.md). Optional environment variables:
% ALT_IDS (comma-separated IDs for a test run), ALT_WEIGHTS (another weight table), ALT_CONFIG (output subfolder).
% Recordings without a trigger for the first rest block are recognised by their trigger count (six instead of seven);
% for them the data before the sham trigger, capped at 6 min, serve as the first rest block.
% Outputs: results/alternative_pipeline/<ALT_CONFIG>/TimeSeries_<Group>.mat   region time courses per block
%          results/alternative_pipeline/<ALT_CONFIG>/FC.mat                   FC_MDD_all, FC_HC_all: subject x condition x 4 x 4
%                                                                             (node order mPFC, IPL, Prec, LTC)
% Needs the NIRS Brain AnalyzIR toolbox, QT-NIRS and the modified toolbox functions on the MATLAB path; the modified
% functions are not included (see matlab/toolbox_placeholders/README.md).
% Run from the repository root:  matlab -batch "run('matlab/alternative_pipeline/run_alternative_pipeline.m')"
P = fileparts(fileparts(fileparts(mfilename('fullpath'))));
if isempty(P) || ~isfolder(fullfile(P, 'data')), P = pwd; end
TAG = getenv('ALT_CONFIG'); outdir = fullfile(P, 'results', 'alternative_pipeline', TAG); if ~isfolder(outdir), mkdir(outdir); end
TEST_IDS = strtrim(split(getenv('ALT_IDS'), ',')); TEST_IDS = TEST_IDS(~cellfun(@isempty, TEST_IDS))';
cohort = readtable(fullfile(P, 'inputs', 'cohort_alternative_pipeline.csv'), 'TextType', 'string');
warning('off', 'all');
groups = {'MDD', 'HC'};
for gi = 1:numel(groups)
Group = groups{gi};
CONN = {'RS0', 'Sham', '2HZ', '10HZ', '25HZ', '40HZ', 'RS1'};
Desired_subjects = cellstr(cohort.ID(cohort.group == string(Group)))';
if ~isempty(TEST_IDS), Desired_subjects = Desired_subjects(ismember(Desired_subjects, TEST_IDS)); end
if isempty(Desired_subjects), fprintf('no %s participants selected\n', Group); continue; end
TDDR = 1;    % motion correction with TDDR
WF = 1;      % wavelet filtering
Regres_SS = 1;   % short-channel regression

%% Channel weights per AAL region

WFILE = getenv('ALT_WEIGHTS'); if isempty(WFILE), WFILE = fullfile(P, 'inputs', 'aal_channel_weights.csv'); end
assert(isfile(WFILE), 'Channel weights not found: %s. The table is not included in the repository; see inputs/README.md.', WFILE);
R = readtable(WFILE, 'TextType', 'char');          % columns source, detector, weight, Name
W_AAL_org = R;
fprintf('AAL regions without channel coverage: %d \n', sum(isnan(W_AAL_org.weight)) / 97)
W_AAL_org(isnan(W_AAL_org.weight), :) = [];

%% Regions of interest (three resting-state networks)

DMN = {'Precuneus_L', 'Precuneus_R',...
    'Angular_L', 'Angular_R',...
    'Temporal_Mid_L', 'Temporal_Mid_R',...
    'Temporal_Inf_L', 'Temporal_Inf_R',...
    'Temporal_Pole_Mid_L', 'Temporal_Pole_Mid_R',...
    'Temporal_Pole_Sup_L', 'Temporal_Pole_Sup_R',...
    'Frontal_Sup_Medial_L', 'Frontal_Sup_Medial_R',...
    'Frontal_Med_Orb_L', 'Frontal_Med_Orb_R'};

FPN = {'Frontal_Inf_Oper_L', 'Frontal_Inf_Oper_R',...
    'Frontal_Inf_Tri_L', 'Frontal_Inf_Tri_R',...
    'Frontal_Mid_L', 'Frontal_Mid_R',...
    'Frontal_Sup_L', 'Frontal_Sup_R',...
    'Parietal_Inf_L', 'Parietal_Inf_R'};

SMN = {'Rolandic_Oper_L', 'Rolandic_Oper_R',...
    'Supp_Motor_Area_L', 'Supp_Motor_Area_R',...
    'Precentral_L', 'Precentral_R',...
    'Postcentral_L', 'Postcentral_R'};

ROIs = [DMN FPN SMN];
ROIx_idx = ismember(W_AAL_org.Name, lower(ROIs));
W_AAL = W_AAL_org(ROIx_idx, :);

num_roi = length(unique(W_AAL.Name));

N_Link = NaN(length(Desired_subjects), length(CONN), num_roi);

%%

Time_Series_IRLS = NaN(length(Desired_subjects), length(CONN), 1833, num_roi);
Time_Series = NaN(length(Desired_subjects), length(CONN), 1833, num_roi);
Good_CH = NaN(length(Desired_subjects), length(CONN), 97);

for sub = 1:length(Desired_subjects)

    % Load the raw recording
    t_sub = tic; fprintf('[%s] %s %s (%d/%d)\n', datestr(now, 'HH:MM:SS'), Group, string(Desired_subjects(sub)), sub, length(Desired_subjects));
    main_folder = fullfile(P, 'data', 'raw', [Group 's'], char(string(Desired_subjects(sub))));
    raw = nirs.io.loadNIRx_SA(main_folder);

    % Name the stimulus channels. Recordings without a trigger for the first rest block carry one trigger fewer.
    JOBS = nirs.modules.RenameStims();
    if numel(raw.stimulus.keys) == 6
        JOBS.listOfChanges = {
            'stim_channel1', 'Sham';
            'stim_channel2', '2HZ';
            'stim_channel3', '10HZ';
            'stim_channel4', '25HZ';
            'stim_channel5', '40HZ';
            'stim_channel6', 'RS1';
            };
    else
        JOBS.listOfChanges = {
            'stim_channel1', 'Sham';
            'stim_channel2', '2HZ';
            'stim_channel3', '10HZ';
            'stim_channel4', '25HZ';
            'stim_channel5', 'RS0';
            'stim_channel6', '40HZ';
            'stim_channel7', 'RS1';
            };
    end
    raw = JOBS.run(raw);
    has_rs0 = any(ismember(raw.stimulus.keys, 'RS0'));

    %% Onset and duration of each condition

    onset = NaN(1, length(CONN));
    for i = 1:length(CONN)
        Condition = CONN{i};
        idx = find(ismember(raw.stimulus.keys, Condition));
        if numel(idx)
            onset(i) = raw.stimulus.values{idx}.onset;
        end
    end
    conn_order = CONN;
    conn_order(isnan(onset)) = [];
    onset(isnan(onset)) = [];
    [A, B] = sort(onset);
    fprintf('Order of the conditions: '); fprintf('%s, ', string(conn_order(B))); fprintf('\n')
    for i = 1:length(conn_order)
        if i == length(conn_order)
            fprintf('Length of %s: %.2f minutes \n', string(conn_order(B(i))), (raw.time(end) - A(i)) / 60)
        else
            fprintf('Length of %s: %.2f minutes \n', string(conn_order(B(i))), (A(i + 1) - A(i)) / 60)
        end
    end

    %% Every condition of the participant

    for con = 1:length(CONN)

        Condition = CONN{con};
        fprintf('----------------- %s, %s --------------------- \n', string(Desired_subjects(sub)), Condition)

        %% Extract the block

        JOBS = nirs.modules.KeepStims();

        if isequal(Condition, 'RS0') && ~has_rs0
            % No trigger for the first rest: use the data before the sham trigger, capped at 6 min
            JOBS.listOfStims = {'Sham'};
            A = raw.stimulus;
            Sham_Onset = A('Sham').onset;
            JOBS = nirs.modules.TrimBaseline(JOBS);
            JOBS.postBaseline = 0;
            JOBS.preBaseline  = Sham_Onset;
            raw_Trim = JOBS.run(raw);
            if raw_Trim.time(end) > 6 * 60
                time_id = find(raw_Trim.time >= 6 * 60);
                raw_Trim.data = raw_Trim.data(1:time_id(1), :);
                raw_Trim.time = raw_Trim.time(1:time_id(1));
            end
        else
            JOBS.listOfStims = {Condition};
            JOBS = nirs.modules.TrimBaseline(JOBS);
            JOBS.preBaseline  = 0;
            JOBS.postBaseline = 6 * 60;   % block length in seconds
            raw_Trim = JOBS.run(raw);
        end

        %% Signal quality: SCI and peak spectral power

        bpFmin = 0.5; bpFmax = 2.33;
        windowSec = 3;
        quality_threshold = 0.7;
        SCI_threshold = 0.8;
        PSP_threshold = 0.1;

        job = nirs.modules.QT();
        job.fCut = [bpFmin bpFmax];
        job.windowSec = windowSec;
        job.qThreshold = quality_threshold;
        job.sciThreshold = SCI_threshold;
        job.pspThreshold = PSP_threshold;
        job.guiFlag = 0;
        qc = job.run(raw_Trim);

        channelsHQ = channels2go(qc);
        good_ch = logical(channelsHQ.include(ismember(channelsHQ.type, 1)));
        Good_CH(sub, con, :) = good_ch;
        fprintf('Good channels (total) = %d \n', sum(good_ch))

        %% Optical density, motion correction, haemoglobin

        JOBS = nirs.modules.OpticalDensity();
        OpticalData = JOBS.run(raw_Trim);

        JOBS = nirs.modules.TDDR();
        JOBS.split_PosNeg = true;
        TDDRData = JOBS.run(OpticalData);

        JOBS = nirs.modules.WaveletFilter();
        JOBS.sthresh =  4;
        JOBS.wbasis = 'sym8';
        JOBS.removeScaling = true;
        WFData = JOBS.run(TDDRData);

        JOBS = nirs.modules.BeerLambertLaw();
        JOBS = nirs.modules.LabelShortSeperation(JOBS);
        JOBS = nirs.modules.KeepTypes(JOBS);
        JOBS.types = 'hbo';
        HBO_TDDR_WF = JOBS.run(WFData);

        HBO_TDDR_WF_prun = HBO_TDDR_WF;
        HBO_TDDR_WF_prun.data = HBO_TDDR_WF_prun.data(:, good_ch);
        HBO_TDDR_WF_prun.probe.link = HBO_TDDR_WF_prun.probe.link(good_ch, :);

        HBO_AllCh = HBO_TDDR_WF;
        HBO_AllCh.data = NaN(size(HBO_TDDR_WF.data));
        HBO_AllCh.data(:, good_ch) = HBO_TDDR_WF_prun.data;

        % Short-separation channels
        N_goodSS = sum(HBO_AllCh.probe.link.ShortSeperation & good_ch);
        SS_Data = HBO_AllCh.data(:, HBO_AllCh.probe.link.ShortSeperation & good_ch);
        fprintf('Good short channels = %d \n', N_goodSS)
        fprintf('Good long channels = %d \n', sum(good_ch) - N_goodSS)

        %% Region time courses (weighted averages over the AAL regions)

        [HBO_AAL, ~] = nirs.util.roiAverage_SA(HBO_AllCh, W_AAL, false, false);
        RegionNames = HBO_AAL.probe.RegionNames;

        HBO_AAL_NoNaN = HBO_AAL;
        NaNColumns = all(isnan(HBO_AAL.data), 1);
        HBO_AAL_NoNaN.data(:, NaNColumns) = [];
        HBO_AAL_NoNaN.probe.link(NaNColumns, :) = [];
        HBO_AAL_NoNaN.probe.RegionNames(NaNColumns) = [];

        % Number of good channels per region
        for ROI_num = 1:length(RegionNames)
            id = ismember(W_AAL.Name, RegionNames(ROI_num));
            ROI_ChWeight = W_AAL.weight(id);
            N_Link(sub, con, ROI_num) = sum(good_ch(find(ROI_ChWeight)));
        end

        %% Region time courses and short channels in one object

        HBO_AAL_SS = HBO_AAL_NoNaN;
        HBO_AAL_SS.data = [HBO_AAL_NoNaN.data SS_Data];
        idx_lg = find(~HBO_AllCh.probe.link.ShortSeperation & good_ch);
        if length(idx_lg) >= size(HBO_AAL_NoNaN.data, 2)
            HBO_AAL_SS.probe.link = [HBO_AllCh.probe.link(idx_lg(1:size(HBO_AAL_NoNaN.data, 2)), :); HBO_AllCh.probe.link(HBO_AllCh.probe.link.ShortSeperation & good_ch, :)];
        else
            idx_lg = find(~HBO_AllCh.probe.link.ShortSeperation);
            HBO_AAL_SS.probe.link = [HBO_AllCh.probe.link(idx_lg(1:size(HBO_AAL_NoNaN.data, 2)), :); HBO_AllCh.probe.link(HBO_AllCh.probe.link.ShortSeperation & good_ch, :)];
        end
        HBO_AAL_SS.probe.link.source(1:size(HBO_AAL_NoNaN.data, 2)) = NaN;
        HBO_AAL_SS.probe.link.detector(1:size(HBO_AAL_NoNaN.data, 2)) = NaN;

        %% Short-channel regression on the region time courses (PCA of the short channels, AR-IRLS)

        if Regres_SS
            jobs = advanced.nirs.modules.ShortDistanceFilter_SA();
            jobs.splittypes = 0;
            HBO_AAL_SS_Filt = jobs.run(HBO_AAL_SS);
            fprintf('%s in the IRLS regression \n', HBO_AAL_SS_Filt.description);
            ROI_data_idx = ~HBO_AAL_SS_Filt.probe.link.ShortSeperation;
            Time_Series_IRLS(sub, con, 1:size(HBO_AAL_SS_Filt.data, 1), ~NaNColumns) = HBO_AAL_SS_Filt.data(:, ROI_data_idx);
        else
            Time_Series(sub, con, 1:size(HBO_AAL_NoNaN.data, 1), :) = HBO_AAL_NoNaN.data;
        end
    end

    fprintf('[%s] %s done in %.0f s\n', datestr(now, 'HH:MM:SS'), string(Desired_subjects(sub)), toc(t_sub));
end

Condition = CONN;
QC_parameters = struct('windowSec', windowSec, 'quality_threshold', quality_threshold, 'SCI_threshold', SCI_threshold, ...
    'PSP_threshold', PSP_threshold, 'bpFmin', bpFmin, 'bpFmax', bpFmax);
filename = sprintf('TimeSeries_%s.mat', Group);
save(fullfile(outdir, filename), 'Time_Series_IRLS', 'Desired_subjects', 'Condition', 'RegionNames', 'Good_CH', 'N_Link', ...
     'QC_parameters', 'DMN', 'FPN', 'SMN', '-v7');
fprintf('[%s] saved %s\n', datestr(now, 'HH:MM:SS'), filename);
end   % groups

%% ---- DMN node aggregation and robust correlation
DMN_Group(1).names = {'precuneus_l', 'precuneus_r'};                                                         % Prec
DMN_Group(2).names = {'frontal_sup_medial_l', 'frontal_sup_medial_r', 'frontal_med_orb_l', 'frontal_med_orb_r'};  % mPFC
DMN_Group(3).names = {'angular_l', 'angular_r'};                                                              % IPL
DMN_Group(4).names = {'temporal_mid_l', 'temporal_mid_r', 'temporal_inf_l', 'temporal_inf_r', ...
                      'temporal_pole_mid_l', 'temporal_pole_mid_r', 'temporal_pole_sup_l', 'temporal_pole_sup_r'};  % LTC
newOrder = [2 3 1 4]; network_labels = {'mPFC', 'IPL', 'Prec', 'LTC'};
FC = struct();
for gi = 1:numel(groups)
    f = fullfile(outdir, sprintf('TimeSeries_%s.mat', groups{gi}));
    if ~isfile(f), continue; end
    S = load(f); TS = S.Time_Series_IRLS; names = lower(S.RegionNames);
    [nS, nC, nT, ~] = size(TS); TSn = NaN(nS, nC, nT, 4);
    for g = 1:4, TSn(:, :, :, g) = nanmean(TS(:, :, :, ismember(names, DMN_Group(g).names)), 4); end
    F = NaN(nS, nC, 4, 4);
    for j = 1:nS, for i = 1:nC
        d = squeeze(TSn(j, i, :, :)); d = d(~all(isnan(d), 2), :);          % drop the unused tail of the padded time axis
        if size(d, 1) < 10 || any(all(isnan(d), 1)), continue; end
        [Rr, ~] = nirs.math.robust_corrcoef(d); F(j, i, :, :) = Rr(newOrder, newOrder);
    end, end
    FC.(['FC_' groups{gi} '_all']) = F; FC.(['Desired_subjects_' groups{gi}]) = S.Desired_subjects;
    fprintf('[%s] FC for %s: %d participants, NaN matrices: %d\n', datestr(now, 'HH:MM:SS'), groups{gi}, nS, sum(any(any(isnan(F), 3), 4), 'all'));
end
FC.condition_names = {'RS0', 'Sham', '2 Hz', '10 Hz', '25 Hz', '40 Hz', 'RS1'}; FC.network_labels = network_labels;
FC.created_on = datestr(now); FC.source = 'run_alternative_pipeline.m';
save(fullfile(outdir, 'FC.mat'), '-struct', 'FC', '-v7');
fprintf('[%s] alternative pipeline finished\n', datestr(now, 'HH:MM:SS'));
