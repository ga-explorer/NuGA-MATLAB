classdef StorageValue < nuga.validations.OracleValue
    %STORAGEVALUE Index-defined data compared bit for bit (port of harness.StorageValue).
    %   The error is the number of entries whose IEEE bit patterns differ.

    properties (SetAccess = protected)
        Data    % double column (row-major ravel of the input, as numpy ravel)
    end

    methods
        function obj = StorageValue(data)
            %STORAGEVALUE StorageValue(data): the doubles of data (a matrix is read row by row).
            data = double(data);
            obj.Data = reshape(data.', [], 1);
        end

        function s = compare(obj, actual)
            %COMPARE Number of bit mismatches; structural for another entry count.
            if ~isa(actual, 'nuga.validations.StorageValue')
                s = nuga.validations.Harness.typeMismatch(actual);
                return;
            end
            if numel(actual.Data) ~= numel(obj.Data)
                s = nuga.validations.Score(Inf, sprintf('%d entries, expected %d', numel(actual.Data), numel(obj.Data)));
                return;
            end
            mismatches = sum(typecast(actual.Data, 'int64') ~= typecast(obj.Data, 'int64'));
            s = nuga.validations.Score(double(mismatches));
        end

        function d = distance(~, ~)
            %DISTANCE NaN (no condition number).
            d = NaN;
        end
    end
end
