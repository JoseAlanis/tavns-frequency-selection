function [brain, controls, allcols] = pipeline_fc_matrices(ts)
% Robust correlation matrices of the node and control time courses (samples x 8 columns: four nodes, four controls).
% brain: the four nodes only (the primary estimator; the control columns never enter it); controls: pairwise fits of
% every control column with every other column; allcols: a joint estimate over all available columns.
n = size(ts,2); brain = safe_corr(ts(:,1:4));
controls = NaN(n); allcols = NaN(n);
for i=5:n
    if any(isfinite(ts(:,i))), controls(i,i)=1; end
    for j=1:i-1
        r=safe_corr(ts(:,[j i])); controls(i,j)=r(1,2); controls(j,i)=r(1,2);
    end
end
cols=find(~all(isnan(ts),1));
if numel(cols)>=2, allcols(cols,cols)=safe_corr(ts(:,cols)); end
end

function r=safe_corr(x)
r=NaN(size(x,2)); x=x(all(isfinite(x),2),:);
if size(x,1)<10 || any(mad(x,1,1)==0), return; end
[r,~]=nirs.math.robust_corrcoef(x);
end
