% qc_export.m -- per-window signal quality (QT-NIRS) of every analysis block of every recorded participant.
%
% Runs QT-NIRS (cardiac band 0.5-2.33 Hz, 3-s windows) on every block of every eligible participant in the timing table
% and saves the per-window scalp coupling index (SCI) and peak spectral power (PSP) arrays, so that quality rules can be
% evaluated afterwards (analysis/qc_rules.py) without rerunning MATLAB.
%
% Inputs : inputs/condition_timing.csv              (analysis windows; from analysis/condition_timing.py)
%          data/raw/{HCs,MDDs}/<ID>/                 (NIRx exports)
% Outputs: results/qc/<ID>_<condition>.mat           sci, psp (channels x windows), link_source/link_detector/link_short
%                                                    (probe order), MeasList (QT channel order), good_ref (channels passing
%                                                    the stricter reference thresholds SCI 0.8 / 70 % of windows), block info
%          results/qc/qc_export.log                  progress and failures
%
% Needs the NIRS Brain AnalyzIR toolbox and QT-NIRS on the MATLAB path.
% Run from the repository root:  matlab -batch "run('matlab/pipeline/qc_export.m')"

P = fileparts(fileparts(fileparts(mfilename('fullpath'))));
if isempty(P) || ~isfolder(fullfile(P, 'data')), P = pwd; end
T = readtable(fullfile(P, 'inputs', 'condition_timing.csv'), 'TextType', 'string');
T = T(~isnan(T.onset_s) & T.eligible, :);
outdir = fullfile(P, 'results', 'qc'); if ~isfolder(outdir), mkdir(outdir); end
logf = fopen(fullfile(outdir, 'qc_export.log'), 'w');
warning('off', 'all');

ids = unique(T.ID, 'stable');
for i = 1:numel(ids)
    id = ids(i); rows = T(T.ID == id, :); grp = rows.group(1);
    folder = fullfile(P, 'data', 'raw', char(grp + "s"), char(id));
    t0 = tic;
    try
        raw = nirs.io.loadNIRx(folder, false);
    catch e1
        f = dir(fullfile(folder, '*.snirf'));
        if isempty(f), fprintf(logf, '%s: LOAD FAILED (%s)\n', id, e1.message); continue; end
        try, raw = nirs.io.loadSNIRF(fullfile(folder, f(1).name));
        catch e2, fprintf(logf, '%s: LOAD FAILED (%s / %s)\n', id, e1.message, e2.message); continue; end
    end
    raw = nirs.modules.LabelShortSeperation().run(raw);
    lk = raw.probe.link; is760 = lk.type == min(lk.type);
    link_source = lk.source(is760); link_detector = lk.detector(is760); link_short = logical(lk.ShortSeperation(is760));  % plain arrays: MATLAB tables are opaque to scipy
    for r = 1:height(rows)
        cond = rows.condition(r); on = rows.onset_s(r); en = rows.end_s(r);
        keep = raw.time >= on & raw.time < en;
        if nnz(keep) < 5 * 30, fprintf(logf, '%s %s: block too short (%d samples)\n', id, cond, nnz(keep)); continue; end
        blk = raw; blk.data = raw.data(keep, :); blk.time = raw.time(keep) - raw.time(find(keep, 1));
        try
            job = nirs.modules.QT(); job.fCut = [0.5 2.33]; job.windowSec = 3; job.qThreshold = 0.7;
            job.sciThreshold = 0.8; job.pspThreshold = 0.1; job.guiFlag = 0;
            qc = job.run(blk); q = qc.qMats;
            sci = q.sci_array; psp = q.power_array;
            ch = channels2go(qc); good_ref = logical(ch.include(ismember(ch.type, 1)));
            info = struct('ID', char(id), 'group', char(grp), 'condition', char(cond), 'onset_s', on, 'end_s', en, ...
                          'n_samples', nnz(keep), 'fs', q.fs, 'window_s', 3, 'samp_per_window', q.sampPerWindow, ...
                          'n_windows', q.n_windows, 'band_Hz', [0.5 2.33], 'sci_thr_ref', 0.8, 'psp_thr_ref', 0.1, 'win_frac_ref', 0.7);
            MeasList = q.MeasList; MeasListAct = q.MeasListAct;
            save(fullfile(outdir, sprintf('%s_%s.mat', id, cond)), 'sci', 'psp', 'link_source', 'link_detector', 'link_short', 'good_ref', 'info', 'MeasList', 'MeasListAct');
            fprintf(logf, '%s %s: ok, %d windows, %d/97 good at the reference thresholds\n', id, cond, q.n_windows, sum(good_ref));
        catch e
            fprintf(logf, '%s %s: QT FAILED (%s)\n', id, cond, e.message);
        end
    end
    fprintf(logf, '%s done in %.0f s\n', id, toc(t0)); fprintf('%s done (%.0f s)\n', id, toc(t0));
end
fclose(logf);
disp('qc_export finished');
