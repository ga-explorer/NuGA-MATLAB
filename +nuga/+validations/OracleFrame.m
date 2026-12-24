classdef OracleFrame < handle
    %ORACLEFRAME A coordinate frame: its metric and the orthogonal map to the reference (Witt) coordinates (port of harness.OracleFrame).
    %   Frames are compared by identity (handle ==), as Python's 'is'.

    properties (SetAccess = protected)
        Name                % text
        Metric              % nuga.validations.DDMatrix
        ToReference         % nuga.validations.DDMatrix
        FromReference       % its transpose
        MetricEntryScale    % max |M(i, j)| (double)
    end

    properties (Dependent)
        MetricInverse       % M^-1 (computed once)
    end

    properties (Hidden, Transient, SetAccess = protected)
        MetricInverseCache = []
    end

    methods
        function obj = OracleFrame(name, metric, toReference)
            %ORACLEFRAME OracleFrame(name, metric, toReference).
            obj.Name = name;
            obj.Metric = metric;
            obj.ToReference = toReference;
            obj.FromReference = toReference.transpose();
            obj.MetricEntryScale = metric.maxAbs();
        end

        function m = get.MetricInverse(obj)
            if isempty(obj.MetricInverseCache)
                obj.MetricInverseCache = obj.Metric.inverse();
            end
            m = obj.MetricInverseCache;
        end

        function t = transportTo(obj, target)
            %TRANSPORTTO The coordinate change from this frame to target (identity for the same frame).
            if obj == target
                t = nuga.validations.DDMatrix.identity(obj.Metric.Rows);
                return;
            end
            t = target.FromReference * obj.ToReference;
        end
    end
end
