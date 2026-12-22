function p=pipeline_provenance(P,rules,weights,timing)
% Fingerprint of one pipeline run: the processing rules, SHA-256 of the pipeline sources, of every toolbox function
% used and of the two input tables, the MATLAB version and the git revision of the repository. Stored in every
% participant file and compared at assembly, so that files from different configurations are never mixed.
here=fileparts(mfilename('fullpath'));
names={'run_pipeline.m','pipeline_fc_matrices.m','pipeline_provenance.m','pipeline_assemble.m'};
code=''; for i=1:numel(names), code=[code names{i} ':' sha(fullfile(here,names{i})) ';']; end
toolnames={'nirs.io.loadNIRx','nirs.modules.QT','qtnirs','nirs.modules.OpticalDensity', ...
    'nirs.modules.TDDR','nirs.math.tddr','nirs.modules.WaveletFilter','nirs.modules.BeerLambertLaw', ...
    'nirs.modules.LabelShortSeperation','advanced.nirs.modules.ShortDistanceFilter_SA', ...
    'nirs.math.ar_irls','nirs.math.robust_corrcoef','nirs.math.mysvd', ...
    'nirs.modules.KeepTypes','nirs.modules.CalculateTotalHb'};
tb=''; for i=1:numel(toolnames), f=which(toolnames{i}); assert(~isempty(f),'Missing toolbox function %s',toolnames{i}); tb=[tb toolnames{i} ':' sha(f) ';']; end
[status,head]=system(sprintf('git -C "%s" rev-parse HEAD',P)); if status~=0, head='unversioned'; end
p=struct('schema_version',2,'rules',rules,'driver_git_hash',strtrim(head), ...
    'code_hashes',code,'toolbox_hashes',tb,'matlab_version',version, ...
    'weights_sha256',sha(weights),'timing_sha256',sha(timing));
end

function s=sha(path)
fid=fopen(path,'rb'); assert(fid>=0,'Cannot read %s',path); cleanup=onCleanup(@() fclose(fid));
md=java.security.MessageDigest.getInstance('SHA-256'); md.update(fread(fid,Inf,'*uint8'));
s=lower(reshape(dec2hex(typecast(md.digest(),'uint8'),2).',1,[]));
end
