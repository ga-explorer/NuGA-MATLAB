classdef MotorStates < nuga.filtering.VersorStates
    %MOTORSTATES The transformations of a group as versors of PGA or CGA.
    %   s = nuga.filtering.MotorStates(geometry)                rigid motions with the error on the body side
    %   s = nuga.filtering.MotorStates(geometry, group, side)
    %
    %     changeOf covarianceOf velocityOf identity
    %
    %   geometry is a nuga.geometry.PGaGeometricSpace for the groups 'translation', 'rotation' and 'rigid', or a conformal space,
    %   which has the group 'similarity' too. The coordinates of a change are a velocity: first the vector a, then the entries
    %   (j, i) of the skew-symmetric matrix W for the pairs i < j in the order (1,2), (1,3), ..., (2,3), ..., and then r for
    %   similarities. A point y moves with a + W y + r y.
    %
    %   geometry.decodeMotion and geometry.motionVersor convert between versors and motions x -> s R x + t.
    %
    %   Example
    %     s = nuga.filtering.MotorStates(nuga.geometry.PGaGeometricSpace.create(3));
    %     g = nuga.filtering.Gaussian(s, s.identity(), s.covarianceOf('Linear', 0.1, 'Angular', 0.02));
    %
    %   See also nuga.filtering.VersorStates, nuga.geometry.RigidVelocity, nuga.filtering.MotorFilter.

    properties (SetAccess = private)
        Geometry
        Group
    end

    properties (SetAccess = private, Hidden)
        N               % the Euclidean dimension
        Fields          % the velocity fields of the generators
    end

    methods
        function obj = MotorStates(geometry, group, side)
            args = {};
            if nargin > 0
                if nargin < 2, group = 'rigid'; end
                if nargin < 3, side = 'body'; end
                if strcmp(group, 'conformal')
                    error('nuga:ValueError', 'A filter needs translations, rotations, rigid motions or similarities.');
                end
                isPga = isa(geometry, 'nuga.geometry.PGaGeometricSpace');
                if isPga && strcmp(group, 'similarity')
                    error('nuga:ValueError', 'PGA versors are Euclidean motions. Use a conformal space for this group.');
                end
                n = geometry.EuclideanSpaceBase.Dimensions;
                fields = nuga.geometry.VelocityField.ofGroup(group, n);
                t = geometry.withVelocityField(geometry.translation(zeros(n, 1)), fields);
                list = arrayfun(@(k) t.BivectorRates(:, :, k), 1:size(t.BivectorRates, 3), 'UniformOutput', false);
                args = {t.Value.BaseSpace, list, side};
            end
            obj@nuga.filtering.VersorStates(args{:});
            if nargin == 0, return; end
            obj.Geometry = geometry;
            obj.Group = char(group);
            obj.N = n;
            obj.Fields = fields;
        end

        function x = identity(obj)
            %IDENTITY The versor that moves nothing.
            x = obj.Geometry.translation(zeros(obj.N, 1));
        end

        function d = changeOf(obj, varargin)
            %CHANGEOF The coordinates of a velocity.
            %   d = s.changeOf('Linear', a, 'Angular', W, 'Scale', r)
            %
            %   W is a skew-symmetric matrix, or the vector of the angular velocity in three dimensions. An error is raised if the
            %   group does not have this velocity.
            o = nuga.filtering.Support.options(struct('Linear', [], 'Angular', [], 'Scale', 0), varargin);
            n = obj.N; f = obj.Fields;
            if isempty(o.Linear), o.Linear = zeros(n, 1); end
            if isempty(o.Angular), o.Angular = zeros(n); end
            if isvector(o.Angular) && n > 1, o.Angular = nuga.geometry.VelocityField.crossMatrix(o.Angular); end
            a = o.Linear(:);
            d = f.Linear.' * a + reshape(f.Angular, n * n, []).' * o.Angular(:) / 2 + f.Scale.' * o.Scale;
            c = f.combine(d);
            near = @(x, y) all(abs(x(:) - y(:)) <= 1e-8 + 1e-5 * abs(y(:)));
            if ~(near(c.Linear, a) && near(c.Angular, o.Angular) && near(c.Scale, o.Scale))
                error('nuga:ValueError', 'The group does not have this velocity.');
            end
        end

        function P = covarianceOf(obj, varargin)
            %COVARIANCEOF Independent errors with one standard deviation for each part of the change.
            %   P = s.covarianceOf('Linear', length, 'Angular', angle, 'Scale', ratio)
            o = nuga.filtering.Support.options(struct('Linear', 0, 'Angular', 0, 'Scale', 0), varargin);
            f = obj.Fields;
            d = any(f.Linear, 1) * o.Linear + reshape(any(any(f.Angular, 1), 2), 1, []) * o.Angular + (f.Scale ~= 0) * o.Scale;
            P = nuga.filtering.Covariance.fromDeviations(d(:));
        end

        function v = velocityOf(obj, change)
            %VELOCITYOF The nuga.geometry.RigidVelocity with these coordinates.
            c = obj.Fields.combine(change);
            v = nuga.geometry.RigidVelocity(c.Linear, c.Angular, c.Scale);
        end
    end
end
