classdef (Hidden) WittMetricQuadraticReport < handle
    %WITTMETRICQUADRATICREPORT Per-check maximum errors and every failed comparison (Python Report).
    %   Port of the dataclass witt_metric_quadratic_validations.Report, shared with
    %   nuga.validations.EuclideanMetricQuadraticValidations. A handle: check and merge update
    %   it in place.
    %
    %   Mapping of the Python fields:
    %     space        -> Space (char)
    %     max_errors   -> Names (1 x k cell of check names, dict insertion order) and MaxErrors
    %     tolerances   -> Tolerances (1 x k doubles, aligned with Names; the two Python dicts
    %                     always have the same keys in the same order)
    %     failures     -> Failures (1 x k cell of nuga.validations.WittMetricQuadraticFailure)
    %     exceptions   -> Exceptions (struct array Space, Check, Trial, Message; Python tuples
    %                     (space, name, trial, "<Type>: <message>"))
    %   Properties unexpected_failures and passed -> UnexpectedFailures (cell) and Passed.
    %
    %   r = nuga.validations.WittMetricQuadraticReport('WittSpace (2, 1)');
    %   r.check('Space: norm squared', 0, @() a - b, 1e-10);

    properties (SetAccess = protected)
        Space = ''                  % space label
        Names = cell(1, 0)          % check names (keys of max_errors / tolerances), insertion order
        MaxErrors = zeros(1, 0)     % maximum error per check (NaN once any trial gave NaN)
        Tolerances = zeros(1, 0)    % tolerance per check
        Failures = cell(1, 0)       % failed comparisons (WittMetricQuadraticFailure)
        Exceptions = struct('Space', {}, 'Check', {}, 'Trial', {}, 'Message', {})
    end

    properties (Hidden, SetAccess = protected)
        Index                       % containers.Map name -> position in Names
    end

    properties (Dependent)
        UnexpectedFailures          % failures not explained by the size of the compared values
        Passed                      % no unexpected failure and no exception
    end

    methods
        function obj = WittMetricQuadraticReport(space)
            %WITTMETRICQUADRATICREPORT Report(space = '').
            if nargin < 1 || isempty(space)
                space = '';
            end
            obj.Space = char(space);
            obj.Index = containers.Map('KeyType', 'char', 'ValueType', 'double');
        end

        function check(obj, name, trial, value, tolerance)
            %CHECK value().Should().BeApproximately(0, tolerance); exceptions count as failures.
            %   value: a callable returning a number or a nuga.validations.WittMetricQuadraticError
            %   (whose Scale is kept). An error raised by value() is recorded in Exceptions and
            %   scores NaN.
            scale = 1.0;
            try
                raw = value();
                if isa(raw, 'nuga.validations.WittMetricQuadraticError')
                    scale = raw.Scale;
                    err = abs(raw.Value);
                else
                    err = abs(nuga.validations.CheckRecorder.toFloat(raw));
                end
            catch ME
                obj.Exceptions(end + 1) = struct('Space', obj.Space, 'Check', char(name), 'Trial', trial, ...
                    'Message', sprintf('%s: %s', nuga.validations.CrossRepCommon.exceptionTypeName(ME), ME.message));
                err = NaN;
            end
            k = obj.position(name);
            obj.Tolerances(k) = tolerance;
            previous = obj.MaxErrors(k);
            if isnan(err) || err > previous
                obj.MaxErrors(k) = err;
            end
            if ~(err <= tolerance)
                obj.Failures{end + 1} = nuga.validations.WittMetricQuadraticFailure(obj.Space, name, trial, err, ...
                    tolerance, scale);
            end
        end

        function merge(obj, other)
            %MERGE Add other's checks as '<other.Space> | <check>' and append its failures and exceptions.
            %   Checks already recorded keep their values; when nothing is new (the same space merged
            %   twice) the failures are not appended again.
            anyNew = false;
            for t = 1:numel(other.Names)
                name = sprintf('%s | %s', other.Space, other.Names{t});
                if isKey(obj.Index, name)
                    continue;
                end
                k = obj.position(name);
                obj.MaxErrors(k) = other.MaxErrors(t);
                obj.Tolerances(k) = other.Tolerances(t);
                anyNew = true;
            end
            if anyNew
                obj.Failures = [obj.Failures, other.Failures];
                obj.Exceptions = [obj.Exceptions, other.Exceptions];
            end
        end

        function f = get.UnexpectedFailures(obj)
            f = obj.Failures(cellfun(@(x) ~x.IsConditioning, obj.Failures));
        end

        function tf = get.Passed(obj)
            tf = isempty(obj.UnexpectedFailures) && isempty(obj.Exceptions);
        end

        function x = maxError(obj, name)
            %MAXERROR max_errors[name] (nuga:KeyError for an unknown check).
            x = obj.MaxErrors(obj.lookup(name));
        end

        function x = tolerance(obj, name)
            %TOLERANCE tolerances[name] (nuga:KeyError for an unknown check).
            x = obj.Tolerances(obj.lookup(name));
        end
    end

    methods (Hidden)
        function k = position(obj, name)
            %POSITION Position of name in Names, appended (max error 0) when new.
            name = char(name);
            if isKey(obj.Index, name)
                k = obj.Index(name);
                return;
            end
            k = numel(obj.Names) + 1;
            obj.Names{k} = name;
            obj.MaxErrors(k) = 0.0;
            obj.Tolerances(k) = 0.0;
            obj.Index(name) = k;
        end

        function k = lookup(obj, name)
            %LOOKUP Position of an existing check name.
            name = char(name);
            if ~isKey(obj.Index, name)
                error('nuga:KeyError', '''%s''', name);
            end
            k = obj.Index(name);
        end
    end
end
