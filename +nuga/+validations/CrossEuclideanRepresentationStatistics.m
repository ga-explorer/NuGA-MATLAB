classdef CrossEuclideanRepresentationStatistics < handle
    %CROSSEUCLIDEANREPRESENTATIONSTATISTICS Errors, success and failure counts, and the first failure message of each representation.
    %   Port of validations/quadratic_bivectors_euclidean.py RepresentationStatistics (C#
    %   RepresentationStatistics), shared by QuadraticBivectorsEuclideanAccuracyEvaluator and
    %   QuadraticSimilitudesEuclideanAccuracyEvaluator. The MATLAB name differs from Python's so
    %   that it does not clash with the class of the same Python name of the Witt evaluators.
    %
    %   s = nuga.validations.CrossEuclideanRepresentationStatistics();
    %   s.record('Canonical', @() measure());
    %   s.Errors.Canonical.getMax(), s.Successes.Canonical, s.Failures.Canonical, s.FirstFailure.Canonical
    %
    %   The Python dictionaries keyed by representation name are structs with one field per name
    %   (Canonical, Sylvester, Witt): Errors (nuga.validations.DataStatistics), Successes and
    %   Failures (counts) and FirstFailure (char, '' until a measurement fails).

    properties (SetAccess = protected)
        Names           % 1 x k cell of the representation names (REPRESENTATION_NAMES)
        Errors          % struct name -> nuga.validations.DataStatistics
        Successes       % struct name -> number of successful measurements
        Failures        % struct name -> number of failed measurements
        FirstFailure    % struct name -> "<ErrorName>: <message>" of the first failure ('' if none)
    end

    methods
        function obj = CrossEuclideanRepresentationStatistics(names)
            %CROSSEUCLIDEANREPRESENTATIONSTATISTICS CrossEuclideanRepresentationStatistics(names = REPRESENTATION_NAMES).
            if nargin < 1 || isempty(names)
                names = nuga.validations.QuadraticBivectorsEuclideanAccuracyEvaluator.REPRESENTATION_NAMES;
            end
            obj.Names = reshape(cellstr(names), 1, []);
            obj.Errors = struct();
            obj.Successes = struct();
            obj.Failures = struct();
            obj.FirstFailure = struct();
            for k = 1:numel(obj.Names)
                name = obj.Names{k};
                obj.Errors.(name) = nuga.validations.DataStatistics();
                obj.Successes.(name) = 0;
                obj.Failures.(name) = 0;
                obj.FirstFailure.(name) = '';
            end
        end

        function record(obj, name, measure)
            %RECORD Run measure(); add its value to the representation's errors, or count a failure.
            %   An error raised by measure, or a non-finite value (nuga:RuntimeError 'Non-finite
            %   error value.'), counts as a failure; the first failure message is kept.
            try
                value = double(measure());
                if ~isfinite(value)
                    error('nuga:RuntimeError', 'Non-finite error value.');
                end
                obj.Errors.(name).add(value);
                obj.Successes.(name) = obj.Successes.(name) + 1;
            catch ME
                obj.Failures.(name) = obj.Failures.(name) + 1;
                if isempty(obj.FirstFailure.(name))
                    obj.FirstFailure.(name) = sprintf('%s: %s', ...
                        nuga.validations.CrossRepCommon.exceptionTypeName(ME), ME.message);
                end
            end
        end
    end
end
