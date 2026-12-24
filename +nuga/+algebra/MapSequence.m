classdef MapSequence < nuga.algebra.LinearMap
    %MAPSEQUENCE Maps on multivectors applied one after the other; the first map acts first.
    %   s = nuga.algebra.MapSequence({f1, f2, ...}). Sequences inside the list are flattened.
    %
    %   See also nuga.algebra.LinearMap, nuga.algebra.Rotor.

    properties (SetAccess = private)
        Maps            % 1 x Count cell array, in the order of application
    end

    properties (Dependent)
        Count           % number of maps
    end

    methods
        function obj = MapSequence(maps)
            %MAPSEQUENCE MapSequence({f1, f2, ...}).
            if nargin == 0 || isempty(maps)
                error('nuga:ValueError', 'A map sequence needs at least one map.');
            end
            obj@nuga.algebra.LinearMap(maps{1}.Algebra);
            flat = cell(1, 0);
            for k = 1:numel(maps)
                if maps{k}.Algebra ~= obj.Algebra
                    error('nuga:ValueError', 'All maps must belong to the same algebra.');
                end
                if isa(maps{k}, 'nuga.algebra.MapSequence')
                    flat = [flat, maps{k}.Maps]; %#ok<AGROW>
                else
                    flat = [flat, maps(k)]; %#ok<AGROW>
                end
            end
            obj.Maps = flat;
        end

        function n = get.Count(obj), n = numel(obj.Maps); end

        function X = apply(obj, X)
            %APPLY The image of a multivector under all maps.
            for k = 1:numel(obj.Maps)
                X = obj.Maps{k}.apply(X);
            end
        end

        function list = intermediate(obj, X)
            %INTERMEDIATE Cell array with X and its image after each map.
            list = {X};
            for k = 1:numel(obj.Maps)
                list{k + 1} = obj.Maps{k}.apply(list{k});
            end
        end

        function v = toVersor(obj)
            %TOVERSOR The single Versor (or ScalingRotor or Rotor) of a sequence of such maps.
            is = @(name) all(cellfun(@(m) isa(m, name), obj.Maps));
            if ~is('nuga.algebra.Versor')
                error('nuga:ValueError', 'The sequence has maps that are not versors.');
            end
            product = obj.Algebra.geometricProduct(cellfun(@(m) m.Multivector, flip(obj.Maps), 'UniformOutput', false));
            if is('nuga.algebra.Rotor')
                v = nuga.algebra.Rotor(product);
            elseif is('nuga.algebra.ScalingRotor')
                v = nuga.algebra.ScalingRotor(product);
            else
                v = nuga.algebra.Versor(product);
            end
        end
    end

    methods (Hidden)
        function Y = bladeImages(obj, blades)
            %BLADEIMAGES Images of the basis blades, one column each.
            Y = obj.apply(nuga.algebra.Multivector.basisBlades(obj.Algebra, blades));
        end
    end
end
