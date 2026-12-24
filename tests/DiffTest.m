classdef DiffTest < matlab.unittest.TestCase
    %DIFFTEST Replay the NuGApy differential recordings (tools/difftest/scenarios.py).
    %   One test per recording. A step fails when MATLAB's result differs from Python's
    %   beyond the recorded relative tolerance, when MATLAB raises where Python does not,
    %   or when Python raises and MATLAB does not.

    properties (TestParameter)
        recording = DiffTest.listRecordings()
    end

    methods (Static)
        function r = listRecordings()
            here = fileparts(mfilename('fullpath'));
            files = dir(fullfile(here, 'difftest', 'data', '*.json'));
            r = struct();
            for k = 1:numel(files)
                [~, name] = fileparts(files(k).name);
                r.(name) = fullfile(files(k).folder, files(k).name);
            end
        end
    end

    methods (TestClassSetup)
        function paths(tc)
            here = fileparts(mfilename('fullpath'));
            addpath(fileparts(here));
            addpath(fullfile(here, 'difftest'));
            % Some scenarios use inputs without an exact solution on purpose, and NuGApy gives the same warnings.
            state = warning('off', 'nuga:NumericalAccuracyWarning');
            tc.addTeardown(@() warning(state));
        end
    end

    methods (Test)
        function replay(tc, recording)
            rep = replayDiff(recording);
            lines = arrayfun(@(r) sprintf('#%d %s %s: %s', r.Id, r.Call, r.Status, r.Detail), rep.Bad(:).', ...
                'UniformOutput', false);
            tc.verifyEmpty(rep.Bad, sprintf('%s: %d failing steps\n%s', rep.Title, numel(rep.Bad), ...
                strjoin(lines(1:min(end, 40)), newline)));
        end
    end
end
