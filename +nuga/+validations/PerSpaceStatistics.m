classdef PerSpaceStatistics < handle
    %PERSPACESTATISTICS One DataStatistics per compared representation (port of cross_rep_common.PerSpaceStatistics).
    %   s = nuga.validations.PerSpaceStatistics({'Canonical', 'Sylvester'})
    %   s.item('Canonical').add(err);  s.addAll(10.0);
    %
    %   Items maps each name to its nuga.validations.DataStatistics (a containers.Map); Names keeps
    %   the names in the given order (Python dict insertion order), which is the printing order.

    properties (SetAccess = protected)
        Names = {}      % 1 x k cell of names, in the given order
        Items           % containers.Map name -> nuga.validations.DataStatistics
    end

    methods
        function obj = PerSpaceStatistics(names)
            %PERSPACESTATISTICS PerSpaceStatistics(names): names is a cell array (or string array) of names.
            if nargin < 1
                names = {};
            end
            names = cellstr(names);
            obj.Names = reshape(names, 1, []);
            obj.Items = containers.Map('KeyType', 'char', 'ValueType', 'any');
            for k = 1:numel(obj.Names)
                obj.Items(obj.Names{k}) = nuga.validations.DataStatistics();
            end
            % a repeated name keeps one entry, at its first position (Python dict semantics)
            [~, first] = unique(obj.Names, 'stable');
            obj.Names = obj.Names(sort(first));
        end

        function s = item(obj, name)
            %ITEM The DataStatistics of one representation (Python statistics[name]).
            if ~isKey(obj.Items, name)
                error('nuga:KeyError', '''%s''', name);
            end
            s = obj.Items(name);
        end

        function addAll(obj, value)
            %ADDALL Add value to every representation's statistics.
            for k = 1:numel(obj.Names)
                stats = obj.Items(obj.Names{k});
                stats.add(value);
            end
        end
    end
end
