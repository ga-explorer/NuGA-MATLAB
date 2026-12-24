classdef (Abstract) NewModulesTestCase < matlab.unittest.TestCase
    %NEWMODULESTESTCASE Shared code of LinalgTest, AlgebraTest, SymmetryTest and SignalsTest.
    %   The reference results in data_new_modules.json come from NuGApy and, in the group "net", from
    %   NuGA.NET. See tools/reference/gen_new_modules.py.

    properties
        R           % struct with one field for each kind of case
    end

    methods
        function loadReference(tc)
            %LOADREFERENCE Put the package on the path and read the reference data.
            here = fileparts(mfilename('fullpath'));
            addpath(fileparts(here));
            tc.R = jsondecode(fileread(fullfile(here, 'data_new_modules.json')));
        end

        function list = cases(tc, name)
            %CASES Cell array of the cases of one kind, each with the fields id, in and out.
            list = tc.R.(name);
            if isstruct(list), list = num2cell(list); end
            list = list(:).';
        end

        function close(tc, actual, expected, tolerance, label)
            %CLOSE Compare with a tolerance relative to max(1, largest expected value). Vectors may differ in orientation.
            actual = double(actual);
            expected = double(expected);
            if numel(expected) == numel(actual) && (isvector(expected) || isvector(actual) || isempty(expected))
                actual = reshape(actual, [], 1);
                expected = reshape(expected, [], 1);
            end
            tc.verifySize(actual, size(expected), label);
            if isequal(size(actual), size(expected)) && ~isempty(actual)
                tc.verifyLessThanOrEqual(max(abs(actual(:) - expected(:))) / max([1.0; abs(expected(:))]), tolerance, label);
            end
        end
    end
end
