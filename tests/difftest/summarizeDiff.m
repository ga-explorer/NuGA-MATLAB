function bad = summarizeDiff(pattern, varargin)
%SUMMARIZEDIFF Replay the recordings matching a pattern and print the failing steps grouped by call.
%   bad = summarizeDiff('grassmann_*') replays tests/difftest/data/grassmann_*.json.
%   Further arguments go to replayDiff. Returns a struct array of the failing steps with the
%   fields Id, Call, Status, Err, Detail and File.
%
%   See also replayDiff

here = fileparts(mfilename('fullpath'));
files = dir(fullfile(here, 'data', [pattern '.json']));
bad = struct('Id', {}, 'Call', {}, 'Status', {}, 'Err', {}, 'Detail', {}, 'File', {});
for k = 1:numel(files)
    tic;
    rep = replayDiff(fullfile(files(k).folder, files(k).name), varargin{:});
    fprintf('%-55s %5.1fs ', rep.Title, toc);
    kinds = fieldnames(rep.Counts);
    for i = 1:numel(kinds)
        fprintf('%s=%d ', kinds{i}, rep.Counts.(kinds{i}));
    end
    fprintf('\n');
    rows = rep.Bad(:).';
    [rows.File] = deal(files(k).name);
    bad = [bad, rows]; %#ok<AGROW>
end
fprintf('\nFailing steps: %d\n', numel(bad));
if isempty(bad)
    return;
end

% Steps that differ only in their target share one line, most frequent first.
keys = strcat({bad.Status}, ' | ', regexprep({bad.Call}, '^#\d+\.', ''));
[names, ~, group] = unique(keys);
counts = accumarray(group(:), 1);
[~, order] = sort(counts, 'descend');
for i = order(:).'
    first = bad(find(group == i, 1));
    fprintf('%4d  %s\n        e.g. %s #%d: %s\n', counts(i), names{i}, first.File, first.Id, ...
        first.Detail(1:min(end, 160)));
end
end
